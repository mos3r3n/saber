/*
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

// Torch first: eckit and atlas define macros that can clash with it
#include <torch/script.h>
#include <torch/torch.h>

#include "saber/latent/LatentDecoder.h"

#include <cmath>
#include <sstream>

#include "atlas/array.h"
#include "atlas/functionspace.h"
#include "atlas/option.h"

#include "eckit/exception/Exceptions.h"

#include "oops/util/Logger.h"

#include "saber/interpolation/Geometry.h"

namespace saber {
namespace latent {

namespace {

constexpr int root = 0;

std::vector<int64_t> toVector(const torch::Tensor & t) {
  const torch::Tensor c = t.to(torch::kCPU).to(torch::kLong).contiguous();
  return std::vector<int64_t>(c.data_ptr<int64_t>(), c.data_ptr<int64_t>() + c.numel());
}

}  // namespace

// -----------------------------------------------------------------------------

static SaberOuterBlockMaker<LatentDecoder> makerLatentDecoder_("LatentDecoder");

// -----------------------------------------------------------------------------

struct LatentDecoder::Network {
  torch::jit::script::Module model;
  torch::Device device{torch::kCPU};
  torch::Dtype dtype{torch::kDouble};
  bool hasPoints = false;      // position of every cell: a linear model on an unstructured mesh
  std::vector<int64_t> shape;  // nc, ny, nx, nz, latent ny, latent nx
  // Graph linearized at z = E(xb), built once and reused at every iteration
  torch::Tensor z, y, u, gtu;

  torch::Tensor in(const std::vector<double> & v, const int o) const {
    // from_blob does not copy; .to() may alias, hence clone()
    return torch::from_blob(const_cast<double *>(v.data()),
                            {1, shape[o], shape[o + 1], shape[o + 2]},
                            torch::kDouble).clone().to(device, dtype);
  }

  static std::vector<double> out(const torch::Tensor & t) {
    const torch::Tensor c = t.detach().to(torch::kCPU, torch::kDouble).contiguous();
    return std::vector<double>(c.data_ptr<double>(), c.data_ptr<double>() + c.numel());
  }

  void linearize(const std::vector<double> & xb) {
    {
      torch::NoGradGuard noGrad;
      z = model.get_method("encode")({in(xb, 0)}).toTensor().detach().clone();
    }
    z.requires_grad_(true);
    y = model.get_method("decode")({z}).toTensor();
    // u -> G^T u is linear, so differentiating it with respect to u gives G
    u = torch::zeros_like(y).requires_grad_(true);
    gtu = torch::autograd::grad({y}, {z}, {u}, /*retain_graph=*/true, /*create_graph=*/true)[0];
  }

  std::vector<double> forward(const std::vector<double> & dz) const {
    return out(torch::autograd::grad({gtu}, {u}, {in(dz, 3)}, true)[0]);
  }

  std::vector<double> adjoint(const std::vector<double> & dx) const {
    return out(torch::autograd::grad({y}, {z}, {in(dx, 0)}, true)[0]);
  }
};

// -----------------------------------------------------------------------------

LatentDecoder::LatentDecoder(const oops::GeometryData & outerGeometryData,
                             const oops::Variables & outerVars,
                             const eckit::Configuration & covarConf,
                             const Parameters_ & params,
                             const oops::FieldSet3D & xb,
                             const oops::FieldSet3D & fg)
  : SaberOuterBlockBase(params, xb.validTime(), outerGeometryData, outerVars),
    net_(std::make_unique<Network>())
{
  oops::Log::trace() << classname() << "::LatentDecoder starting" << std::endl;

  // The root task reads the file and tells the others what it holds
  const eckit::mpi::Comm & comm = outerGeometryData.comm();
  std::vector<int64_t> levels, nameCodes, size{-1, 0, 0, 0};
  std::string message;
  if (comm.rank() == root) {
    try {
      net_->model = torch::jit::load(params.modelPath.value(), torch::kCPU);
      net_->shape = toVector(net_->model.attr("shape").toTensor());
      levels = toVector(net_->model.attr("levels").toTensor());
      nameCodes = toVector(net_->model.attr("names").toTensor());
      const int64_t n0 = net_->shape.size(), n1 = levels.size(), n2 = nameCodes.size();
      size = {n0, n1, n2, net_->model.hasattr("lonlat")};
    } catch (const std::exception & e) {
      const std::string text = e.what();  // the first line; the rest is a backtrace of torch
      message = text.substr(0, text.find('\n'));
      size[0] = -1;
    }
  }
  comm.broadcast(size.begin(), size.end(), root);
  if (size[0] < 0) {
    throw eckit::UserError("LatentDecoder: cannot read " + params.modelPath.value() + ": "
                           + message, Here());
  }
  net_->shape.resize(size[0]);
  levels.resize(size[1]);
  nameCodes.resize(size[2]);
  net_->hasPoints = size[3];
  for (auto * v : {&net_->shape, &levels, &nameCodes}) comm.broadcast(v->begin(), v->end(), root);
  const std::string names(nameCodes.begin(), nameCodes.end());

  // Channel order comes from the file. Outer variables unknown to the network (for example
  // hydrometeors) get zero covariance here, leaving them to other hybrid components.
  std::stringstream ss(names);
  std::string name;
  for (size_t jj = 0; std::getline(ss, name, ','); ++jj) {
    if (!outerVars.has(name) || !xb.has(name)) {
      throw eckit::UserError("LatentDecoder: network variable " + name + " is missing from the "
        "increment or the background. Is it in 'state variables to inverse' of the "
        "interpolation block?", Here());
    }
    if (outerVars[name].getLevels() != levels[jj] || xb[name].shape(1) != levels[jj]) {
      throw eckit::UserError("LatentDecoder: wrong number of levels for " + name, Here());
    }
    channelVars_.push_back(outerVars[name]);
  }
  for (const auto & var : outerVars) {
    if (!channelVars_.has(var.name())) {
      zeroVars_.push_back(var);
      oops::Log::info() << "Info     : LatentDecoder: no covariance for " << var.name()
                        << std::endl;
    }
  }

  // Latent grid
  const interpolation::Geometry geom(params.latentGeom.value(), outerGeometryData.comm());
  // Nothing is interpolated from it if the model side is a mesh. OOPS then need not build a mesh of
  // it, which fails for some numbers of tasks.
  innerGeomData_.reset(new oops::GeometryData(geom.functionSpace(), geom.fields(), true,
                                              outerGeometryData.comm(), !net_->hasPoints));
  innerVars_.push_back("latent");
  innerVars_["latent"].setLevels(net_->shape[3]);

  if (params.checkBackground.value()) checkBackground(outerGeometryData, xb);

  if (net_->hasPoints && params.distributed.value() && params.device.value() == "cpu") {
    // Linear: no background needed
    net_->model = torch::jit::script::Module();
    mesh_ = std::make_unique<MeshDecoder>(params.modelPath.value(), outerGeometryData, channelVars_,
                                          innerGeomData_->functionSpace(),
                                          params.singlePrecision.value());
    oops::Log::trace() << classname() << "::LatentDecoder done" << std::endl;
    return;
  }

  checkPoints(outerGeometryData);

  // Linearize at the background (not the first guess), so B is the same in all outer loops
  const std::vector<double> xbGlobal = gather(outerGeometryData, channelVars_, xb);
  if (outerGeometryData.comm().rank() == root) {
    net_->device = torch::Device(params.device.value());
    net_->dtype = params.singlePrecision.value() ? torch::kFloat : torch::kDouble;
    net_->model.to(net_->device, net_->dtype);
    net_->model.eval();
    net_->linearize(xbGlobal);
  }

  oops::Log::info() << "Info     : LatentDecoder: " << net_->shape[0] << " channels on "
                    << net_->shape[2] << "x" << net_->shape[1] << " -> " << net_->shape[3]
                    << " on " << net_->shape[5] << "x" << net_->shape[4] << std::endl;
  oops::Log::trace() << classname() << "::LatentDecoder done" << std::endl;
}

// -----------------------------------------------------------------------------

LatentDecoder::~LatentDecoder() = default;

// -----------------------------------------------------------------------------

void LatentDecoder::checkBackground(const oops::GeometryData & geom,
                                    const oops::FieldSet3D & xb) const {
  // The file holds the mean of every channel in the training data. The mean of the background must
  // be similar; it is not if the levels are reversed, or if units or variables differ.
  const eckit::mpi::Comm & comm = geom.comm();
  std::vector<double> file(net_->shape[0], 0.0), here(net_->shape[0] + 1, 0.0);
  int64_t bad = 0;  // missing values are huge numbers
  int known = 0;
  if (comm.rank() == root) {
    known = net_->model.hasattr("mean");
    if (known) {
      const torch::Tensor t = net_->model.attr("mean").toTensor().to(torch::kDouble).flatten();
      known = (t.numel() == net_->shape[0]);
      if (known) file = Network::out(t);
    }
  }
  comm.broadcast(known, root);
  if (!known) return;
  comm.broadcast(file.begin(), file.end(), root);
  const auto ghost = atlas::array::make_view<int, 1>(geom.functionSpace().ghost());
  size_t offset = 0;
  for (const auto & var : channelVars_) {
    const auto view = atlas::array::make_view<double, 2>(xb[var.name()]);
    for (atlas::idx_t jj = 0; jj < ghost.shape(0); ++jj) {
      if (ghost(jj) != 0) continue;
      for (int jl = 0; jl < var.getLevels(); ++jl) {
        if (std::isfinite(view(jj, jl)) && std::abs(view(jj, jl)) < 1.0e20) {
          here[offset + jl] += view(jj, jl);
        } else {
          ++bad;
        }
      }
      if (offset == 0) here.back() += 1.0;
    }
    offset += var.getLevels();
  }
  comm.allReduceInPlace(here.begin(), here.end(), eckit::mpi::sum());
  comm.allReduceInPlace(bad, eckit::mpi::sum());
  if (bad > 0) {
    throw eckit::UserError("LatentDecoder: the background has " + std::to_string(bad)
      + " missing or invalid values. If it is interpolated to a regular grid, some points are too far "
      "from the mesh: increase 'regional nn fill distance in km'", Here());
  }
  for (size_t jj = 0; jj < file.size(); ++jj) here[jj] /= here.back();

  std::string problem;
  offset = 0;
  for (const auto & var : channelVars_) {
    const int n = var.getLevels();
    double diff = 0.0, reversed = 0.0, change = 0.0, worst = 0.0;
    for (int jl = 0; jl < n; ++jl) {
      const double d = here[offset + jl] - file[offset + jl];
      diff += d * d;
      worst = std::max(worst, std::abs(d));
      reversed += std::pow(here[offset + n - 1 - jl] - file[offset + jl], 2);
      change += std::pow(file[offset + n - 1 - jl] - file[offset + jl], 2);
    }
    oops::Log::info() << "Info     : LatentDecoder: " << var.name() << ", area mean at the first and "
                      << "last level: background " << here[offset] << " " << here[offset + n - 1]
                      << ", training " << file[offset] << " " << file[offset + n - 1]
                      << ", largest difference " << worst << std::endl;
    // Only variables with a clear vertical structure can show the order of the levels
    const std::string & name = var.name();
    const bool temperature = (name == "air_temperature");
    const bool humidity = (name.find("water_vapor") != std::string::npos);
    const bool pressure = (name == "air_pressure_at_surface");
    if ((temperature || humidity) && change > 0.0 && reversed < diff) {
      problem += " The levels of " + name + " are in the reverse order.";
    }
    const double limit = temperature ? 20.0 : humidity ? 0.01 : pressure ? 5000.0 : 50.0;
    if (worst > limit) {
      problem += " " + name + " differs by up to " + std::to_string(worst) + ".";
    }
    offset += n;
  }
  if (!problem.empty()) {
    throw eckit::UserError("LatentDecoder: the background does not look like the training data."
      + problem + " Check variables, units and order of the levels, or set 'check background: false'",
      Here());
  }
}

// -----------------------------------------------------------------------------

void LatentDecoder::checkPoints(const oops::GeometryData & geom) const {
  // A model for an unstructured mesh holds the position of every cell. A wrong mesh or another
  // order of the cells would not be noticed otherwise. A regular grid must run eastward first and
  // then northward, with nx and ny as in the file.
  oops::Variables var;
  var.push_back("lonlat");
  var["lonlat"].setLevels(2);
  atlas::Field field = geom.functionSpace().createField<double>(
    atlas::option::name("lonlat") | atlas::option::levels(2));
  const auto lonlat = atlas::array::make_view<double, 2>(geom.functionSpace().lonlat());
  auto view = atlas::array::make_view<double, 2>(field);
  for (atlas::idx_t jj = 0; jj < view.shape(0); ++jj) {
    view(jj, 0) = lonlat(jj, 0);
    view(jj, 1) = lonlat(jj, 1);
  }
  oops::FieldSet3D fset(validTime_, geom.comm());
  fset.add(field);
  const std::vector<double> here = gather(geom, var, fset);
  if (geom.comm().rank() != root) return;
  const size_t npt = net_->shape[1] * net_->shape[2];
  if (!net_->hasPoints) {
    const size_t nx = net_->shape[2];
    const double * lon = here.data();
    const double * lat = lon + npt;
    if (nx > 1 && npt > nx) {
      const double step = lat[nx] - lat[0];
      if (!(step > 0.0) || std::remainder(lon[1] - lon[0], 360.0) <= 0.0
          || std::abs(lat[nx - 1] - lat[0]) > 0.5 * step || std::abs(lon[nx] - lon[0]) > 0.5 * step) {
        throw eckit::UserError("LatentDecoder: the grid in the yaml does not run eastward and then "
          "northward with nx = " + std::to_string(nx) + " and ny = " + std::to_string(npt / nx)
          + ". Are nx and ny exchanged, or is 'y_numbering: 1' missing?", Here());
      }
    }
    return;
  }
  const std::vector<double> file = Network::out(net_->model.attr("lonlat").toTensor());
  const double deg = M_PI / 180.0;
  for (size_t jj = 0; jj < npt; ++jj) {
    const double dlat = here[npt + jj] - file[npt + jj];
    const double dlon = std::remainder(here[jj] - file[jj], 360.0) * std::cos(file[npt + jj] * deg);
    if (std::hypot(dlat, dlon) > 1.0e-3) {  // about 100 m
      throw eckit::UserError("LatentDecoder: cell " + std::to_string(jj + 1) + " is at "
        + std::to_string(here[jj]) + " " + std::to_string(here[npt + jj]) + " but at "
        + std::to_string(file[jj]) + " " + std::to_string(file[npt + jj])
        + " in the model file: it was made for another mesh", Here());
    }
  }
}

// -----------------------------------------------------------------------------

void LatentDecoder::multiply(oops::FieldSet3D & fset) const {
  oops::Log::trace() << classname() << "::multiply starting" << std::endl;
  if (mesh_) {
    fset.fieldSet() = mesh_->multiply(fset["latent"]);
  } else {
    std::vector<double> v = gather(*innerGeomData_, innerVars_, fset);
    if (outerGeometryData_.comm().rank() == root) v = net_->forward(v);
    fset.fieldSet() = scatter(outerGeometryData_, channelVars_, v);
  }
  for (const auto & var : zeroVars_) {
    atlas::Field field = outerGeometryData_.functionSpace().createField<double>(
      atlas::option::name(var.name()) | atlas::option::levels(var.getLevels()));
    atlas::array::make_view<double, 2>(field).assign(0.0);
    field.metadata().set("interp_type", "default");
    fset.fieldSet().add(field);
  }
  oops::Log::trace() << classname() << "::multiply done" << std::endl;
}

// -----------------------------------------------------------------------------

void LatentDecoder::multiplyAD(oops::FieldSet3D & fset) const {
  oops::Log::trace() << classname() << "::multiplyAD starting" << std::endl;
  if (mesh_) {
    atlas::FieldSet result;
    result.add(mesh_->multiplyAD(fset.fieldSet()));
    fset.fieldSet() = result;
  } else {
    std::vector<double> v = gather(outerGeometryData_, channelVars_, fset);
    if (outerGeometryData_.comm().rank() == root) v = net_->adjoint(v);
    fset.fieldSet() = scatter(*innerGeomData_, innerVars_, v);
  }
  oops::Log::trace() << classname() << "::multiplyAD done" << std::endl;
}

// -----------------------------------------------------------------------------

std::vector<double> LatentDecoder::gather(const oops::GeometryData & geom,
                                          const oops::Variables & vars,
                                          const oops::FieldSet3D & fset) const {
  const bool isOuter = (&geom == &outerGeometryData_);
  const size_t npt = isOuter ? net_->shape[1] * net_->shape[2] : net_->shape[4] * net_->shape[5];
  const bool isRoot = (geom.comm().rank() == root);
  std::vector<double> v(isRoot ? npt * net_->shape[isOuter ? 0 : 3] : 0);
  size_t offset = 0;
  for (const auto & var : vars) {
    const atlas::idx_t nlev = var.getLevels();
    atlas::Field global = geom.functionSpace().createField<double>(
      atlas::option::name(var.name()) | atlas::option::levels(nlev)
      | atlas::option::global(root));
    geom.functionSpace().gather(fset[var.name()], global);
    if (isRoot) {
      if (static_cast<size_t>(global.shape(0)) != npt) {
        throw eckit::UserError("LatentDecoder: the grid in the yaml has "
          + std::to_string(global.shape(0)) + " points but the network expects "
          + std::to_string(npt), Here());
      }
      const auto view = atlas::array::make_view<double, 2>(global);
      for (atlas::idx_t jlev = 0; jlev < nlev; ++jlev) {
        for (size_t jj = 0; jj < npt; ++jj) {
          v[(offset + jlev) * npt + jj] = view(jj, jlev);
        }
      }
    }
    offset += nlev;
  }
  return v;
}

// -----------------------------------------------------------------------------

atlas::FieldSet LatentDecoder::scatter(const oops::GeometryData & geom,
                                       const oops::Variables & vars,
                                       const std::vector<double> & v) const {
  const bool isRoot = (geom.comm().rank() == root);
  atlas::FieldSet result;
  size_t offset = 0;
  for (const auto & var : vars) {
    const atlas::idx_t nlev = var.getLevels();
    const auto options = atlas::option::name(var.name()) | atlas::option::levels(nlev);
    atlas::Field global = geom.functionSpace().createField<double>(
      options | atlas::option::global(root));
    if (isRoot) {
      auto view = atlas::array::make_view<double, 2>(global);
      const size_t npt = global.shape(0);
      for (atlas::idx_t jlev = 0; jlev < nlev; ++jlev) {
        for (size_t jj = 0; jj < npt; ++jj) {
          view(jj, jlev) = v[(offset + jlev) * npt + jj];
        }
      }
    }
    atlas::Field local = geom.functionSpace().createField<double>(options);
    atlas::array::make_view<double, 2>(local).assign(0.0);
    geom.functionSpace().scatter(global, local);
    local.metadata().set("interp_type", "default");
    local.set_dirty();  // halo points are not filled by scatter
    result.add(local);
    offset += nlev;
  }
  return result;
}

// -----------------------------------------------------------------------------

void LatentDecoder::print(std::ostream & os) const {
  os << classname();
}

// -----------------------------------------------------------------------------

}  // namespace latent
}  // namespace saber
