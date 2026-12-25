/*
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "atlas/field.h"

#include "oops/base/FieldSet3D.h"
#include "oops/base/GeometryData.h"
#include "oops/base/Variables.h"
#include "oops/util/parameters/Parameter.h"
#include "oops/util/parameters/RequiredParameter.h"

#include "saber/blocks/SaberBlockParametersBase.h"
#include "saber/blocks/SaberOuterBlockBase.h"
#include "saber/latent/MeshDecoder.h"

namespace saber {
namespace latent {

// -----------------------------------------------------------------------------

class LatentDecoderParameters : public SaberBlockParametersBase {
  OOPS_CONCRETE_PARAMETERS(LatentDecoderParameters, SaberBlockParametersBase)

 public:
  /// File written by `train_ae_b.py export` or `train_mesh_b.py export`
  oops::RequiredParameter<std::string> modelPath{"model path", this};
  /// Coarse regional grid carrying the latent channels
  oops::RequiredParameter<eckit::LocalConfiguration> latentGeom{"latent geometry", this};
  /// "cpu" or, with a CUDA build of libtorch, "cuda"
  oops::Parameter<std::string> device{"device", "cpu", this};
  /// Single precision is faster, but too inexact for strict adjoint tests
  oops::Parameter<bool> singlePrecision{"single precision", false, this};
  /// Stop if the background does not look like the training data (order of levels, units, variables)
  oops::Parameter<bool> checkBackground{"check background", true, this};
  /// Models on an unstructured mesh: every task computes the cells it owns. false: root task only
  oops::Parameter<bool> distributed{"distributed", true, this};

  oops::Variables mandatoryActiveVars() const override {return oops::Variables();}
};

// -----------------------------------------------------------------------------

/// \brief Outer block applying the Jacobian G of an autoencoder's decoder.
///
/// B = G(xb) G(xb)^T with G = dD/dz at z = E(xb). The latent variance is inside
/// the model file, so the central block is ID (or a unit-variance correlation).
/// The model side is a regular grid or an unstructured mesh (shape nc, 1, number of cells); on a mesh
/// the points are ordered by their global index and no interpolation block is needed.
/// Models on a mesh are applied by all tasks, see MeshDecoder.
/// Otherwise the network runs on the root task; fields are gathered and scattered.
class LatentDecoder : public SaberOuterBlockBase {
 public:
  static const std::string classname() {return "saber::latent::LatentDecoder";}

  typedef LatentDecoderParameters Parameters_;

  LatentDecoder(const oops::GeometryData &,
                const oops::Variables &,
                const eckit::Configuration &,
                const Parameters_ &,
                const oops::FieldSet3D &,
                const oops::FieldSet3D &);
  virtual ~LatentDecoder();

  const oops::GeometryData & innerGeometryData() const override {return *innerGeomData_;}
  const oops::Variables & innerVars() const override {return innerVars_;}

  void multiply(oops::FieldSet3D &) const override;    // G dz
  void multiplyAD(oops::FieldSet3D &) const override;  // G^T dx

 private:
  struct Network;  // hides libtorch from this header

  void print(std::ostream &) const override;

  /// Compare the points of an unstructured mesh with those of the model file, or the order of the
  /// points of a regular grid
  void checkPoints(const oops::GeometryData &) const;
  /// Compare the mean profiles of the background with those of the training data
  void checkBackground(const oops::GeometryData &, const oops::FieldSet3D &) const;
  /// Distributed fields -> [channel][point] on the root task
  std::vector<double> gather(const oops::GeometryData &, const oops::Variables &,
                             const oops::FieldSet3D &) const;
  /// [channel][point] on the root task -> distributed fields
  atlas::FieldSet scatter(const oops::GeometryData &, const oops::Variables &,
                          const std::vector<double> &) const;

  std::unique_ptr<oops::GeometryData> innerGeomData_;
  oops::Variables innerVars_;
  oops::Variables channelVars_;  // outer variables in the network's channel order
  oops::Variables zeroVars_;     // outer variables the network does not know
  std::unique_ptr<Network> net_;
  std::unique_ptr<MeshDecoder> mesh_;
};

// -----------------------------------------------------------------------------

}  // namespace latent
}  // namespace saber
