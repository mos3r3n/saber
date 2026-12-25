/*
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

// Torch first: eckit and atlas define macros that can clash with it
#include <torch/script.h>
#include <torch/torch.h>

#include "saber/latent/MeshDecoder.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <map>

#include "atlas/array.h"
#include "atlas/option.h"

#include "eckit/exception/Exceptions.h"
#include "eckit/mpi/Comm.h"

#include "oops/util/Logger.h"
#include "oops/util/Timer.h"

namespace saber {
namespace latent {

namespace {

constexpr int root = 0;
constexpr int64_t zero = 0, one = 1;
using atlas::array::make_view;
using atlas::idx_t;
using torch::indexing::Slice;

/// Libtorch starts one thread per core if nothing else is said, which is far too many when every
/// core has its own MPI task. Unless OMP_NUM_THREADS is set, use one thread, and restore the number
/// afterwards because OpenMP shares it with the rest of the program.
class Threads {
 public:
  Threads() : before_(torch::get_num_threads()), change_(!std::getenv("OMP_NUM_THREADS")) {
    if (change_) torch::set_num_threads(1);
  }
  ~Threads() {if (change_) torch::set_num_threads(before_);}
 private:
  const int before_;
  const bool change_;
};

/// Positions of the owned points in the local fields, and their global index from 0
void owned(const atlas::FunctionSpace & fs, std::vector<idx_t> & local, std::vector<int64_t> & global) {
  const auto ghost = make_view<int, 1>(fs.ghost());
  const auto index = make_view<atlas::gidx_t, 1>(fs.global_index());
  for (idx_t jj = 0; jj < ghost.shape(0); ++jj) {
    if (ghost(jj) == 0) {
      local.push_back(jj);
      global.push_back(index(jj) - 1);
    }
  }
}

/// Send a tensor that only the root task has to all tasks, in the wanted precision
torch::Tensor broadcast(const eckit::mpi::Comm & comm, torch::Tensor t, const torch::Dtype dtype) {
  std::vector<int64_t> shape(5, 0);
  if (comm.rank() == root) {
    t = t.detach().to(torch::kCPU, dtype).contiguous().clone();
    shape[0] = t.dim();
    for (int jj = 0; jj < t.dim(); ++jj) shape[jj + 1] = t.size(jj);
  }
  comm.broadcast(shape.begin(), shape.end(), root);
  if (comm.rank() != root) {
    t = torch::empty(std::vector<int64_t>(shape.begin() + 1, shape.begin() + 1 + shape[0]), dtype);
  }
  // in pieces, because the count of an MPI message is a 32-bit integer
  char * p = static_cast<char *>(t.data_ptr());
  const size_t total = t.numel() * t.element_size(), piece = 1UL << 28;
  for (size_t jj = 0; jj < total; jj += piece) {
    comm.broadcast(p + jj, p + std::min(total, jj + piece), root);
  }
  return t;
}

/// Sum of a tensor over all tasks
void sum(const eckit::mpi::Comm & comm, torch::Tensor & t) {
  if (comm.size() == 1) return;
  if (t.dtype() == torch::kFloat) {
    comm.allReduceInPlace(t.data_ptr<float>(), t.data_ptr<float>() + t.numel(), eckit::mpi::sum());
  } else {
    comm.allReduceInPlace(t.data_ptr<double>(), t.data_ptr<double>() + t.numel(), eckit::mpi::sum());
  }
}

/// Values [row][point] of the root task -> [row, owned point] on every task
torch::Tensor distribute(const oops::GeometryData & geom, const std::vector<idx_t> & local,
                         const int64_t rows, const torch::Tensor & all, const torch::Dtype dtype) {
  const bool isRoot = (geom.comm().rank() == root);
  torch::Tensor result = torch::empty({rows, static_cast<int64_t>(local.size())}, dtype);
  constexpr int64_t chunk = 64;  // rows at a time, to limit the memory of the root task
  for (int64_t first = 0; first < rows; first += chunk) {
    const int64_t n = std::min(chunk, rows - first);
    const auto options = atlas::option::name("part") | atlas::option::levels(n);
    atlas::Field global = geom.functionSpace().createField<double>(options
                                                                   | atlas::option::global(root));
    if (isRoot) {
      const torch::Tensor t = all.index({Slice(first, first + n)}).to(torch::kDouble).contiguous();
      auto view = make_view<double, 2>(global);
      ASSERT(view.shape(0) == t.size(1));
      const double * p = t.data_ptr<double>();
      for (idx_t jj = 0; jj < view.shape(0); ++jj) {
        for (int64_t jl = 0; jl < n; ++jl) view(jj, jl) = p[jl * view.shape(0) + jj];
      }
    }
    atlas::Field field = geom.functionSpace().createField<double>(options);
    geom.functionSpace().scatter(global, field);
    const auto view = make_view<double, 2>(field);
    torch::Tensor part = torch::empty({n, static_cast<int64_t>(local.size())}, torch::kDouble);
    double * p = part.data_ptr<double>();
    for (int64_t jl = 0; jl < n; ++jl) {
      for (size_t jj = 0; jj < local.size(); ++jj) *p++ = view(local[jj], jl);
    }
    result.index_put_({Slice(first, first + n)}, part.to(dtype));
  }
  return result;
}

}  // namespace

// -----------------------------------------------------------------------------

struct MeshDecoder::Data {
  torch::Dtype dtype;
  int64_t nc, nz, ny, nx, nb;                       // channels, latent channels and grid, functions
  std::vector<idx_t> cells, points;                 // owned cells, sorted by block; latent points
  std::vector<int64_t> pointIndex;                  // global index of the latent points
  std::vector<std::pair<int64_t, int64_t>> blocks;  // first and number of cells of every block
  torch::Tensor phi;                                // [cell, function]
  torch::Tensor size;                               // [cell, channel]
  torch::Tensor near;                               // 3 x 3 latent points of the blocks [9, block]
  torch::Tensor D;                                  // [function * channel, latent channel * 9]
  bool correlated;
  int64_t first, count, pad;                        // latent channels of this task
  torch::Tensor shortK, longK, scale, mix;         // shortK [y, x * count, latent channel]

  /// Convolution that links the channels, zero outside of the latent grid. The same as
  /// torch::conv2d(z, short, padding = pad), but as matrix products, which is many times faster for
  /// few output channels. [latent channel, point] -> [1, count, ny + 2 pad - h + 1, nx + ...]
  torch::Tensor applyShort(const torch::Tensor & z) const {
    const int64_t h = shortK.size(0), edge = 2 * pad - h + 1;
    torch::Tensor y = torch::zeros({1, count, ny + edge, nx + edge}, dtype);
    for (int64_t ky = 0; ky < h; ++ky) {
      const torch::Tensor part = torch::mm(shortK[ky], z).reshape({h, count, ny, nx});
      for (int64_t kx = 0; kx < h; ++kx) {
        y[0].narrow(1, pad - ky, ny).narrow(2, pad - kx, nx).add_(part[kx]);
      }
    }
    return y;
  }

  torch::Tensor applyShortAD(const torch::Tensor & y) const {
    const int64_t h = shortK.size(0);
    torch::Tensor z = torch::zeros({nz, ny * nx}, dtype);
    torch::Tensor part = torch::empty({h, count, ny, nx}, dtype);
    for (int64_t ky = 0; ky < h; ++ky) {
      for (int64_t kx = 0; kx < h; ++kx) {
        part[kx].copy_(y[0].narrow(1, pad - ky, ny).narrow(2, pad - kx, nx));
      }
      z.addmm_(shortK[ky].t(), part.reshape({h * count, ny * nx}));
    }
    return z;
  }
};

// -----------------------------------------------------------------------------

MeshDecoder::MeshDecoder(const std::string & path, const oops::GeometryData & outer,
                         const oops::Variables & vars, const atlas::FunctionSpace & latent,
                         const bool singlePrecision)
  : outer_(outer), latent_(latent), vars_(vars), data_(std::make_unique<Data>())
{
  util::Timer timer("saber::latent::MeshDecoder", "MeshDecoder");
  const eckit::mpi::Comm & comm = outer.comm();
  const bool isRoot = (comm.rank() == root);
  Data & d = *data_;
  d.dtype = singlePrecision ? torch::kFloat : torch::kDouble;
  const torch::NoGradGuard noGrad;
  const Threads threads;

  std::map<std::string, torch::Tensor> file;
  if (isRoot) {
    const torch::jit::script::Module model = torch::jit::load(path, torch::kCPU);
    for (const auto & b : model.named_buffers()) file[b.name] = b.value;
  }
  std::vector<int64_t> head(8);
  if (isRoot) {
    const torch::Tensor s = file.at("shape").to(torch::kLong).contiguous();
    std::copy(s.data_ptr<int64_t>(), s.data_ptr<int64_t>() + 6, head.begin());
    head[6] = file.at("phi").size(2);
    head[7] = file.count("corr.long");
  }
  comm.broadcast(head.begin(), head.end(), root);
  d.nc = head[0];
  d.nz = head[3];
  d.ny = head[4];
  d.nx = head[5];
  d.nb = head[6];
  d.correlated = head[7];

  // Latent points of this task
  owned(latent, d.points, d.pointIndex);
  int64_t total = d.points.size();
  comm.allReduceInPlace(total, eckit::mpi::sum());
  if (total != d.ny * d.nx) {
    throw eckit::UserError("LatentDecoder: the latent grid in the yaml has " + std::to_string(total)
      + " points but the network expects " + std::to_string(d.ny * d.nx), Here());
  }

  int64_t ncell = 0;
  {
    std::vector<idx_t> local;
    std::vector<int64_t> global;
    owned(outer.functionSpace(), local, global);
    ncell = local.size();
  }
  comm.allReduceInPlace(ncell, eckit::mpi::sum());
  if (ncell != head[2]) {
    throw eckit::UserError("LatentDecoder: the mesh has " + std::to_string(ncell) + " cells but "
      + path + " was made for another mesh with " + std::to_string(head[2]), Here());
  }

  // Position of the cells, their block and the values of the functions there
  std::vector<int64_t> index;
  owned(outer.functionSpace(), d.cells, index);
  torch::Tensor info;
  if (isRoot) {
    const torch::Tensor back = file.at("back").to(torch::kLong);
    const torch::Tensor width = torch::tensor(file.at("phi").size(1));
    info = torch::cat({file.at("lonlat").to(torch::kDouble),
                       back.div(width, "floor").to(torch::kDouble).unsqueeze(0),
                       file.at("phi").flatten(0, 1).index_select(0, back).t().to(torch::kDouble)});
  }
  info = distribute(outer, d.cells, 3 + d.nb, info, torch::kDouble);

  // A wrong mesh or another order of the cells would not be noticed otherwise
  const auto lonlat = make_view<double, 2>(outer.functionSpace().lonlat());
  const auto a = info.accessor<double, 2>();
  double worst = 0.0;
  for (size_t jj = 0; jj < d.cells.size(); ++jj) {
    const double lat = a[1][jj];
    const double dlon = std::remainder(lonlat(d.cells[jj], 0) - a[0][jj], 360.0)
                        * std::cos(lat * M_PI / 180.0);
    worst = std::max(worst, std::hypot(lonlat(d.cells[jj], 1) - lat, dlon));
  }
  comm.allReduceInPlace(worst, eckit::mpi::max());
  if (worst > 1.0e-3) {  // about 100 m
    throw eckit::UserError("LatentDecoder: cells are up to " + std::to_string(worst) + " degrees away "
      "from their position in " + path + ": it was made for another mesh", Here());
  }

  // Cells sorted by block; every block needs 3 x 3 latent points
  const torch::Tensor order = torch::argsort(info[2], /*stable=*/true, 0, false);
  {
    std::vector<idx_t> sorted(d.cells.size());
    const auto o = order.accessor<int64_t, 1>();
    for (size_t jj = 0; jj < sorted.size(); ++jj) sorted[jj] = d.cells[o[jj]];
    d.cells = sorted;
  }
  info = info.index_select(1, order);
  std::vector<int64_t> near;
  const auto b = info.accessor<double, 2>();
  int64_t last = -1;
  for (size_t jj = 0; jj < d.cells.size(); ++jj) {
    const int64_t block = std::llround(b[2][jj]);
    if (block != last) {
      d.blocks.emplace_back(jj, 0);
      for (int64_t dy = -1; dy <= 1; ++dy) {
        for (int64_t dx = -1; dx <= 1; ++dx) {
          const int64_t ky = std::clamp<int64_t>(block / d.nx + dy, 0, d.ny - 1);
          const int64_t kx = std::clamp<int64_t>(block % d.nx + dx, 0, d.nx - 1);
          near.push_back(ky * d.nx + kx);
        }
      }
      last = block;
    }
    ++d.blocks.back().second;
  }
  const int64_t nblock = d.blocks.size();
  d.near = torch::tensor(near, torch::kLong).reshape({nblock, 9}).t().contiguous();
  d.phi = info.index({Slice(3)}).t().to(d.dtype).contiguous();

  // Size of the error: error units, spread, taper and weights of the channels in one factor
  torch::Tensor size;
  if (isRoot) {
    size = file.at("spread") * file.at("unit") * file.at("taper") / file.at("w").unsqueeze(1);
  }
  d.size = distribute(outer, d.cells, d.nc, size, d.dtype).t().contiguous();
  size = torch::Tensor();

  d.D = broadcast(comm, isRoot ? file.at("D").flatten(1) : torch::Tensor(), d.dtype);

  // Correlation: this task computes the latent channels first ... first + count - 1
  if (d.correlated) {
    const int64_t n = comm.size(), r = comm.rank();
    d.first = d.nz * r / n;
    d.count = d.nz * (r + 1) / n - d.first;
    const auto mine = Slice(d.first, d.first + d.count);
    d.shortK = broadcast(comm, isRoot ? file.at("corr.short") : torch::Tensor(), torch::kFloat)
                 .index({mine}).to(d.dtype).clone();
    d.longK = broadcast(comm, isRoot ? file.at("corr.long") : torch::Tensor(), torch::kFloat)
                .index({mine}).to(d.dtype).clone();
    d.scale = broadcast(comm, isRoot ? file.at("corr.scale")[0] : torch::Tensor(), d.dtype)
                .index({mine}).clone();
    d.mix = broadcast(comm, isRoot ? file.at("corr.mix").flatten(1) : torch::Tensor(), d.dtype);
    const int64_t h = d.shortK.size(3);
    d.pad = d.longK.size(3) / 2 + h / 2;
    d.shortK = d.shortK.permute({2, 3, 0, 1}).reshape({h, h * d.count, d.nz}).contiguous().clone();
  }

  std::vector<double> load{static_cast<double>(d.cells.size()), static_cast<double>(nblock)};
  std::vector<double> most(load);
  comm.allReduceInPlace(load.begin(), load.end(), eckit::mpi::sum());
  comm.allReduceInPlace(most.begin(), most.end(), eckit::mpi::max());
  oops::Log::info() << "Info     : LatentDecoder: distributed over " << comm.size()
                    << " tasks with the partition of the model; per task at most " << most[0]
                    << " cells (mean " << load[0] / comm.size() << ") in " << most[1]
                    << " latent cells (mean " << load[1] / comm.size() << ")" << std::endl;
}

// -----------------------------------------------------------------------------

MeshDecoder::~MeshDecoder() = default;

// -----------------------------------------------------------------------------

atlas::FieldSet MeshDecoder::multiply(const atlas::Field & latent) const {
  util::Timer timer("saber::latent::MeshDecoder", "multiply");
  const Data & d = *data_;
  const eckit::mpi::Comm & comm = outer_.comm();
  const torch::NoGradGuard noGrad;
  const Threads threads;

  // Latent field on all tasks
  torch::Tensor z = torch::zeros({d.nz, d.ny * d.nx}, torch::kDouble);
  {
    const auto view = make_view<double, 2>(latent);
    double * p = z.data_ptr<double>();
    for (size_t jj = 0; jj < d.points.size(); ++jj) {
      for (int64_t jl = 0; jl < d.nz; ++jl) {
        p[jl * d.ny * d.nx + d.pointIndex[jj]] = view(d.points[jj], jl);
      }
    }
  }
  z = z.to(d.dtype);
  sum(comm, z);

  if (d.correlated) {
    torch::Tensor y = torch::zeros_like(z);
    if (d.count > 0) {
      torch::Tensor t = d.applyShort(z);
      t = torch::conv2d(t, d.longK, {}, one, zero, one, d.count)[0] * d.scale;
      y.index_put_({Slice(d.first, d.first + d.count)}, t.flatten(1));
    }
    sum(comm, y);
    z = torch::mm(d.mix, y);
  }

  // Owned cells
  const int64_t ncell = d.cells.size(), nblock = d.blocks.size();
  torch::Tensor x = torch::empty({ncell, d.nc}, d.dtype);
  if (ncell > 0) {
    // [latent channel, 9, block] -> [block, function, channel]
    const torch::Tensor local = z.index_select(1, d.near.flatten()).reshape({d.nz * 9, nblock});
    const torch::Tensor c = torch::mm(local.t(), d.D.t()).reshape({nblock, d.nb, d.nc});
    for (int64_t jb = 0; jb < nblock; ++jb) {
      torch::Tensor part = x.narrow(0, d.blocks[jb].first, d.blocks[jb].second);
      torch::mm_out(part, d.phi.narrow(0, d.blocks[jb].first, d.blocks[jb].second), c[jb]);
    }
    x.mul_(d.size);
  }
  x = x.to(torch::kDouble);
  const double * p = x.data_ptr<double>();
  atlas::FieldSet result;
  int64_t offset = 0;
  for (const auto & var : vars_) {
    atlas::Field field = outer_.functionSpace().createField<double>(
      atlas::option::name(var.name()) | atlas::option::levels(var.getLevels()));
    auto view = make_view<double, 2>(field);
    view.assign(0.0);
    for (int64_t jj = 0; jj < ncell; ++jj) {
      for (int jl = 0; jl < var.getLevels(); ++jl) view(d.cells[jj], jl) = p[jj * d.nc + offset + jl];
    }
    field.metadata().set("interp_type", "default");
    field.set_dirty();  // halo points are not filled
    result.add(field);
    offset += var.getLevels();
  }
  return result;
}

// -----------------------------------------------------------------------------

atlas::Field MeshDecoder::multiplyAD(const atlas::FieldSet & fset) const {
  util::Timer timer("saber::latent::MeshDecoder", "multiplyAD");
  const Data & d = *data_;
  const eckit::mpi::Comm & comm = outer_.comm();
  const torch::NoGradGuard noGrad;
  const Threads threads;

  const int64_t ncell = d.cells.size(), nblock = d.blocks.size();
  torch::Tensor z = torch::zeros({d.nz, d.ny * d.nx}, d.dtype);
  if (ncell > 0) {
    torch::Tensor x = torch::empty({ncell, d.nc}, torch::kDouble);
    double * p = x.data_ptr<double>();
    int64_t offset = 0;
    for (const auto & var : vars_) {
      const auto view = make_view<double, 2>(fset[var.name()]);
      for (int64_t jj = 0; jj < ncell; ++jj) {
        for (int jl = 0; jl < var.getLevels(); ++jl) p[jj * d.nc + offset + jl] = view(d.cells[jj], jl);
      }
      offset += var.getLevels();
    }
    x = x.to(d.dtype).mul_(d.size);
    torch::Tensor c = torch::empty({nblock, d.nb, d.nc}, d.dtype);
    for (int64_t jb = 0; jb < nblock; ++jb) {
      torch::Tensor part = c[jb];
      torch::mm_out(part, d.phi.narrow(0, d.blocks[jb].first, d.blocks[jb].second).t(),
                    x.narrow(0, d.blocks[jb].first, d.blocks[jb].second));
    }
    const torch::Tensor local = torch::mm(c.flatten(1), d.D).t().reshape({d.nz, 9 * nblock});
    z.index_add_(1, d.near.flatten(), local);
  }
  sum(comm, z);

  if (d.correlated) {
    const torch::Tensor y = torch::mm(d.mix.t(), z);
    z = torch::zeros_like(y);
    if (d.count > 0) {
      torch::Tensor t = y.index({Slice(d.first, d.first + d.count)}).reshape({d.count, d.ny, d.nx});
      t = (t * d.scale).unsqueeze(0);
      t = torch::conv_transpose2d(t, d.longK, {}, one, zero, zero, d.count);
      z = d.applyShortAD(t);
    }
    sum(comm, z);
  }
  z = z.to(torch::kDouble);

  atlas::Field latent = latent_.createField<double>(atlas::option::name("latent")
                                                    | atlas::option::levels(d.nz));
  auto view = make_view<double, 2>(latent);
  view.assign(0.0);
  const double * p = z.data_ptr<double>();
  for (size_t jj = 0; jj < d.points.size(); ++jj) {
    for (int64_t jl = 0; jl < d.nz; ++jl) {
      view(d.points[jj], jl) = p[jl * d.ny * d.nx + d.pointIndex[jj]];
    }
  }
  latent.metadata().set("interp_type", "default");
  latent.set_dirty();
  return latent;
}

// -----------------------------------------------------------------------------

}  // namespace latent
}  // namespace saber
