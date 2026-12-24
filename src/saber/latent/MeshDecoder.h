/*
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#pragma once

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "atlas/field.h"
#include "atlas/functionspace.h"

#include "oops/base/GeometryData.h"
#include "oops/base/Variables.h"

namespace saber {
namespace latent {

// -----------------------------------------------------------------------------

/// \brief Linear latent model on an unstructured mesh, applied by all tasks.
///
/// Every task computes the increment of the cells it owns, so the work follows the partition of the
/// model (METIS for MPAS). Only fields on the small latent grid are exchanged. The horizontal
/// correlation is shared out by latent channel.
///
///   x = S D3x3 M C(z)     C: correlation, M: mixing of channels, D: decoder, S: size and taper
class MeshDecoder {
 public:
  /// The model file is only read by the root task
  MeshDecoder(const std::string & path, const oops::GeometryData & outer,
              const oops::Variables & vars, const atlas::FunctionSpace & latent,
              const bool singlePrecision);
  ~MeshDecoder();

  atlas::FieldSet multiply(const atlas::Field & latent) const;
  atlas::Field multiplyAD(const atlas::FieldSet & fset) const;

 private:
  struct Data;  // hides libtorch from this header

  const oops::GeometryData & outer_;
  const atlas::FunctionSpace latent_;
  const oops::Variables vars_;
  std::unique_ptr<Data> data_;
};

// -----------------------------------------------------------------------------

}  // namespace latent
}  // namespace saber
