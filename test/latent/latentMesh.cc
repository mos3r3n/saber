/*
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

// LatentDecoder on an unstructured mesh that is distributed as in mpas-jedi (Geometry.cc):
// increment against the values from Python, adjoint, and refusal of another mesh.
// Files: latent_mesh.ts and latent_mesh.txt, made by create_mesh_test.py.

#include <cfenv>  // NOLINT(build/c++11)

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <vector>

#include "atlas/array.h"
#include "atlas/functionspace.h"
#include "atlas/library.h"
#include "atlas/mesh/actions/BuildHalo.h"
#include "atlas/mesh/Mesh.h"
#include "atlas/mesh/MeshBuilder.h"
#include "atlas/option.h"

#include "eckit/config/LocalConfiguration.h"
#include "eckit/exception/Exceptions.h"
#include "eckit/mpi/Comm.h"
#include "eckit/runtime/Main.h"

#include "oops/base/FieldSet3D.h"
#include "oops/base/GeometryData.h"
#include "oops/base/Variables.h"
#include "oops/util/DateTime.h"

#include "saber/latent/LatentDecoder.h"

using atlas::gidx_t;
using atlas::idx_t;
using atlas::array::make_view;

namespace {

struct Global {
  std::vector<double> lon, lat;
  std::vector<std::array<int, 3>> tri;
  std::vector<double> ref;  // [channel][cell]
};

atlas::FunctionSpace makeMesh(const Global & g, const eckit::mpi::Comm & comm) {
  const int n = g.lon.size(), rank = comm.rank(), size = comm.size();
  // Partition by longitude, so that the owned cells are scattered over the global numbering
  std::vector<int> order(n), part(n), local(n);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) {return g.lon[a] < g.lon[b];});
  for (int jj = 0; jj < n; ++jj) part[order[jj]] = static_cast<int>(1L * jj * size / n);
  std::vector<int> count(size, 0);
  for (int jj = 0; jj < n; ++jj) local[jj] = ++count[part[jj]];  // 1-based, as in Fortran
  std::vector<int> nodes;
  for (int jj = 0; jj < n; ++jj) if (part[jj] == rank) nodes.push_back(jj);
  std::set<int> halo;
  std::vector<std::array<gidx_t, 3>> tri;
  std::vector<gidx_t> triIndex;
  for (size_t jt = 0; jt < g.tri.size(); ++jt) {
    if (part[g.tri[jt][0]] != rank) continue;
    tri.push_back({g.tri[jt][0] + 1, g.tri[jt][1] + 1, g.tri[jt][2] + 1});
    triIndex.push_back(jt);
    for (const int k : g.tri[jt]) if (part[k] != rank) halo.insert(k);
  }
  nodes.insert(nodes.end(), halo.begin(), halo.end());
  std::vector<double> lon, lat;
  std::vector<int> ghost, partition;
  std::vector<gidx_t> index;
  std::vector<idx_t> remote;
  for (const int k : nodes) {
    lon.push_back(g.lon[k]);
    lat.push_back(g.lat[k]);
    ghost.push_back(part[k] != rank);
    partition.push_back(part[k]);
    index.push_back(k + 1);
    remote.push_back(local[k]);
  }
  eckit::LocalConfiguration config;
  config.set("mpi_comm", comm.name());
  const atlas::mesh::MeshBuilder builder{};
  atlas::Mesh mesh = builder(lon, lat, ghost, index, remote, 1, partition, tri, triIndex,
                             std::vector<std::array<gidx_t, 4>>{}, std::vector<gidx_t>{}, config);
  atlas::mesh::actions::build_halo(mesh, 1);
  return atlas::functionspace::NodeColumns(mesh, config);
}

template <typename F>
void onOwned(const atlas::FunctionSpace & fs, const F & f) {
  const auto ghost = make_view<int, 1>(fs.ghost());
  const auto index = make_view<gidx_t, 1>(fs.global_index());
  for (idx_t jj = 0; jj < ghost.shape(0); ++jj) if (!ghost(jj)) f(jj, index(jj) - 1);
}

}  // namespace

int main(int argc, char ** argv) {
  eckit::Main::initialise(argc, argv);
  atlas::initialize(argc, argv);
  int status = 0;
  // Invalid operations stop the program, as in applications with OOPS_TRAPFPE=1
#ifdef __GLIBC__
  feenableexcept(FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW);
#endif
  {
    const eckit::mpi::Comm & comm = eckit::mpi::comm();
    Global g;
    std::ifstream file("latent_mesh.txt");
    int n, nt, nz, nl, lx, ly;
    double lon0, lat0;
    file >> n >> nt >> nz >> nl >> lx >> ly >> lon0 >> lat0;
    ASSERT(file.good());
    const int nc = 4 * nz + 1;
    g.lon.resize(n); g.lat.resize(n); g.tri.resize(nt); g.ref.resize(nc * n);
    for (int jj = 0; jj < n; ++jj) file >> g.lon[jj] >> g.lat[jj];
    for (auto & t : g.tri) file >> t[0] >> t[1] >> t[2];
    for (auto & v : g.ref) file >> v;
    ASSERT(!file.fail());

    // T, q, u, v on all levels, surface pressure, and one variable the model does not know
    const std::vector<std::string> names{"air_temperature", "water_vapor_mixing_ratio_wrt_moist_air",
      "eastward_wind", "northward_wind", "air_pressure_at_surface", "cloud_liquid_water"};
    oops::Variables vars;
    for (const auto & v : names) {
      vars.push_back(v);
      vars[v].setLevels(v == "air_pressure_at_surface" ? 1 : nz);
    }
    eckit::LocalConfiguration conf, latent, grid, proj;
    proj.set("type", "mercator");
    proj.set("longitude0", lon0);
    grid.set("type", "regional");
    grid.set("nx", lx);
    grid.set("ny", ly);
    grid.set("dx", 36000.0);
    grid.set("dy", 36000.0);
    grid.set("lonlat(centre)", std::vector<double>{lon0, lat0});
    grid.set("y_numbering", 1);
    grid.set("projection", proj);
    latent.set("function space", "StructuredColumns");
    latent.set("partitioner", "checkerboard");
    latent.set("halo", 1);
    latent.set("grid", grid);
    conf.set("saber block name", "LatentDecoder");
    conf.set("model path", "latent_mesh.ts");
    conf.set("latent geometry", latent);
    saber::latent::LatentDecoderParameters params;
    params.deserialize(conf);

    const util::DateTime date("2026-01-01T00:00:00Z");
    // Similar to the mean of the training data in create_mesh_test.py, top level first
    const auto value = [&](const std::string & name, int jl) {
      if (name == "air_temperature") return 203.0 + 100.0 * jl / (nz - 1);
      if (name == "water_vapor_mixing_ratio_wrt_moist_air") return 0.016 * std::pow(1.0 * jl / (nz - 1), 2);
      return name == "air_pressure_at_surface" ? 1.005e5 : 0.5;
    };
    const auto fields = [&](const atlas::FunctionSpace & fs, const bool reversed = false) {
      oops::FieldSet3D x(date, comm);
      for (const auto & v : vars) {
        atlas::Field f = fs.createField<double>(atlas::option::name(v.name())
                                                | atlas::option::levels(v.getLevels()));
        auto view = make_view<double, 2>(f);
        for (idx_t jj = 0; jj < view.shape(0); ++jj) {
          for (idx_t jl = 0; jl < view.shape(1); ++jl) {
            view(jj, jl) = value(v.name(), reversed ? view.shape(1) - 1 - jl : jl);
          }
        }
        x.add(f);
      }
      return x;
    };

    const auto run = [&](const Global & g2, const bool reversed = false) {
      const atlas::FunctionSpace fs = makeMesh(g2, comm);
      const oops::GeometryData geom(fs, atlas::FieldSet(), true, comm);
      const oops::FieldSet3D xb = fields(fs, reversed);
      return std::make_pair(fs, std::make_unique<saber::latent::LatentDecoder>(
        geom, vars, eckit::LocalConfiguration(), params, xb, xb));
    };

    // The root task alone, then all tasks
    for (const bool distributed : {false, true}) {
    params = saber::latent::LatentDecoderParameters();
    conf.set("distributed", distributed);
    params.deserialize(conf);
    // 1. increment of a known latent field
    const atlas::FunctionSpace fs = makeMesh(g, comm);
    const oops::GeometryData geom(fs, atlas::FieldSet(), true, comm);
    const oops::FieldSet3D xb = fields(fs);
    const saber::latent::LatentDecoder block(geom, vars, eckit::LocalConfiguration(), params, xb, xb);
    const atlas::FunctionSpace & ls = block.innerGeometryData().functionSpace();
    atlas::Field z = ls.createField<double>(atlas::option::name("latent") | atlas::option::levels(nl));
    auto zv = make_view<double, 2>(z);
    zv.assign(0.0);
    onOwned(ls, [&](idx_t jj, gidx_t k) {
      for (int jl = 0; jl < nl; ++jl) zv(jj, jl) = std::sin(1.0 + k + 0.37 * jl);
    });
    oops::FieldSet3D x(date, comm);
    x.add(z);
    block.multiply(x);
    double diff = 0.0, norm = 0.0, unknown = 0.0;
    int channel = 0;
    for (const auto & v : names) {
      const auto xv = make_view<double, 2>(x[v]);
      onOwned(fs, [&](idx_t jj, gidx_t k) {
        for (idx_t jl = 0; jl < xv.shape(1); ++jl) {
          if (v == names.back()) {
            unknown += std::abs(xv(jj, jl));
          } else {
            const double r = g.ref[(channel + jl) * n + k];
            diff += std::pow(xv(jj, jl) - r, 2);
            norm += r * r;
          }
        }
      });
      channel += xv.shape(1);
    }
    comm.allReduceInPlace(diff, eckit::mpi::sum());
    comm.allReduceInPlace(norm, eckit::mpi::sum());
    comm.allReduceInPlace(unknown, eckit::mpi::sum());
    const double error = std::sqrt(diff / norm);

    // 2. adjoint
    double lhs = 0.0, rhs = 0.0;
    oops::FieldSet3D y = fields(fs);
    for (const auto & v : names) {
      auto yv = make_view<double, 2>(y[v]);
      const auto xv = make_view<double, 2>(x[v]);
      yv.assign(0.0);
      onOwned(fs, [&](idx_t jj, gidx_t k) {
        for (idx_t jl = 0; jl < yv.shape(1); ++jl) {
          yv(jj, jl) = std::cos(2.0 + 0.7 * k + 1.3 * jl);
          lhs += yv(jj, jl) * xv(jj, jl);
        }
      });
    }
    block.multiplyAD(y);
    const auto av = make_view<double, 2>(y["latent"]);
    onOwned(ls, [&](idx_t jj, gidx_t) {
      for (int jl = 0; jl < nl; ++jl) rhs += av(jj, jl) * zv(jj, jl);
    });
    comm.allReduceInPlace(lhs, eckit::mpi::sum());
    comm.allReduceInPlace(rhs, eckit::mpi::sum());
    const double adjoint = std::abs(lhs - rhs) / std::abs(lhs);

    // 3. reversed levels must be refused by all tasks, and another order of the cells
    bool upsideDown = false;
    try {
      run(g, true);
    } catch (const eckit::Exception & e) {
      upsideDown = std::string(e.what()).find("reverse order") != std::string::npos;
    }
    bool refused = true;
    if (comm.size() == 1) {
      Global g2 = g;
      std::swap(g2.lon[10], g2.lon[20]);
      std::swap(g2.lat[10], g2.lat[20]);
      refused = false;
      try {
        run(g2);
      } catch (const eckit::Exception & e) {
        refused = std::string(e.what()).find("another mesh") != std::string::npos;
      }
    }
    if (comm.rank() == 0) {
      std::cout << (distributed ? "all tasks" : "root task only") << "\n"
                << "increment: relative difference to Python " << error << "\n"
                << "adjoint: relative error " << adjoint << "\n"
                << "unknown variable: " << unknown << "\n"
                << "reversed levels refused: " << (upsideDown ? "yes" : "NO") << "\n"
                << "other mesh refused: " << (refused ? "yes" : "NO") << std::endl;
    }
    if (error > 1.0e-6 || adjoint > 1.0e-12 || unknown != 0.0 || !refused || !upsideDown) status = 1;
    }
  }
  atlas::finalize();
  return status;
}
