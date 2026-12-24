# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.

# Tests of the LatentDecoder block: ctest -R saber_latent
# They need neither jedi-model-data nor Python, unlike the other SABER tests.

message( STATUS "SABER LatentDecoder tests activated" )

file( MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/Data )
foreach( item testinput testref latent_quench.ts latent_qg.ts latent_mesh.ts latent_mesh.txt )
    execute_process( COMMAND ${CMAKE_COMMAND} -E create_symlink
                     ${CMAKE_CURRENT_SOURCE_DIR}/${item}
                     ${CMAKE_CURRENT_BINARY_DIR}/${item} )
endforeach()

# Increments from a single point, and adjoint test, on 1 and 2 MPI tasks
if( ENABLE_QUENCH )
    foreach( mpi 1 2 )
        ecbuild_add_test( TARGET  saber_latent_quench_${mpi}
                          MPI     ${mpi}
                          OMP     1
                          COMMAND saber_quench_error_covariance_toolbox.x
                          ARGS    testinput/latent_quench.yaml )
    endforeach()

    # A grid that does not match the network must stop with a clear message
    ecbuild_add_test( TARGET  saber_latent_wrong_grid
                      MPI     1
                      OMP     1
                      COMMAND saber_quench_error_covariance_toolbox.x
                      ARGS    testinput/latent_wrong_grid.yaml )
    set_tests_properties( saber_latent_wrong_grid PROPERTIES
                          PASS_REGULAR_EXPRESSION "but the network expects" )
endif()

# Model side on an unstructured mesh, built and distributed in the same way as in MPAS-JEDI
ecbuild_add_executable( TARGET  saber_latent_mesh.x
                        SOURCES latentMesh.cc
                        LIBS    saber
                        NOINSTALL )
foreach( mpi 1 2 4 )
    ecbuild_add_test( TARGET  saber_latent_mesh_${mpi}
                      MPI     ${mpi}
                      OMP     1
                      COMMAND saber_latent_mesh.x )
endforeach()

# 3D-Var with the QG toy model, if OOPS is built in the same bundle
if( TARGET qg AND TARGET qg_forecast.x AND TARGET qg_hofx.x )
    ecbuild_add_executable( TARGET  saber_qg_4dvar.x
                            SOURCES saberQg4DVar.cc
                            LIBS    qg saber
                            NOINSTALL )

    # Fixtures: "ctest -R saber_latent_qg_3dvar" also runs the steps that make its input
    ecbuild_add_test( TARGET  saber_latent_qg_truth
                      OMP     1
                      COMMAND qg_forecast.x
                      ARGS    testinput/latent_qg_truth.yaml )
    ecbuild_add_test( TARGET  saber_latent_qg_background
                      OMP     1
                      COMMAND qg_forecast.x
                      ARGS    testinput/latent_qg_background.yaml )
    ecbuild_add_test( TARGET  saber_latent_qg_obs
                      OMP     1
                      COMMAND qg_hofx.x
                      ARGS    testinput/latent_qg_obs.yaml )
    ecbuild_add_test( TARGET  saber_latent_qg_3dvar
                      OMP     1
                      COMMAND saber_qg_4dvar.x
                      ARGS    testinput/latent_qg_3dvar.yaml )
    set_tests_properties( saber_latent_qg_truth PROPERTIES
                          FIXTURES_SETUP    saber_latent_qg_truth )
    set_tests_properties( saber_latent_qg_background saber_latent_qg_obs PROPERTIES
                          FIXTURES_REQUIRED saber_latent_qg_truth
                          FIXTURES_SETUP    saber_latent_qg_input )
    set_tests_properties( saber_latent_qg_3dvar PROPERTIES
                          FIXTURES_REQUIRED saber_latent_qg_input )
endif()
