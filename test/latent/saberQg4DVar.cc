/*
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

// Variational DA with the OOPS QG toy model and a SABER background error

#include "model/instantiateQgLocalizationFactory.h"
#include "model/QgObsTraits.h"
#include "model/QgTraits.h"
#include "oops/runs/Run.h"
#include "oops/runs/Variational.h"
#include "saber/oops/instantiateCovarFactory.h"

int main(int argc,  char ** argv) {
  oops::Run run(argc, argv);
  qg::instantiateQgLocalizationFactory<qg::QgTraits>();
  saber::instantiateCovarFactory<qg::QgTraits>();
  oops::Variational<qg::QgTraits, qg::QgObsTraits> var;
  return run.execute(var);
}
