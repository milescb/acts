/** TRACCC library, part of the ACTS project (R&D line)
 *
 * (c) 2026 CERN for the benefit of the ACTS project
 *
 * Mozilla Public License Version 2.0
 */

// Local include(s).
#include "traccc/examples/cuda/full_chain_service.hpp"

// Project include(s).
#include "traccc/cuda/utils/make_magnetic_field.hpp"
#include "traccc/io/read_detector.hpp"
#include "traccc/io/read_detector_description.hpp"
#include "traccc/io/read_magnetic_field.hpp"

// CUDA include(s).
#include <cuda_runtime_api.h>

// System include(s).
#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

/// Helper macro for checking the return value of CUDA function calls
#define CUDA_ERROR_CHECK(EXP)                                            \
  do {                                                                   \
    const cudaError_t errorCode = EXP;                                   \
    if (errorCode != cudaSuccess) {                                      \
      throw std::runtime_error(std::string("Failed to run " #EXP " (") + \
                               cudaGetErrorString(errorCode) + ")");     \
    }                                                                    \
  } while (false)

namespace traccc::cuda {

full_chain_service::full_chain_service(vecmem::memory_resource& host_mr,
                                       config cfg, int device_id,
                                       std::unique_ptr<const Logger> ilogger)
    : messaging(ilogger->clone()),
      m_device_id(device_id),
      m_config(std::move(cfg)),
      m_host_mr(host_mr),
      m_pinned_host_mr(),
      m_cached_pinned_host_mr(m_pinned_host_mr),
      m_vecmem_stream(device_id),
      m_stream(m_vecmem_stream.stream()),
      m_device_mr(device_id),
      m_cached_device_mr(m_device_mr),
      m_copy(m_stream.cudaStream()),
      m_det_descr(host_mr),
      m_det_cond(host_mr),
      m_device_det_descr(std::vector<unsigned int>{}, m_device_mr, &host_mr,
                         vecmem::data::buffer_type::resizable),
      m_device_det_cond(0, m_device_mr),
      m_clusterization({m_cached_device_mr, &m_cached_pinned_host_mr}, m_copy,
                       m_stream, m_config.clustering),
      m_measurement_sorting({m_cached_device_mr, &m_cached_pinned_host_mr},
                            m_copy, m_stream,
                            ilogger->cloneWithSuffix("MeasSortingAlg")),
      m_spacepoint_formation({m_cached_device_mr, &m_cached_pinned_host_mr},
                             m_copy, m_stream,
                             ilogger->cloneWithSuffix("SpFormationAlg")),
      m_seeding(m_config.seedfinder, m_config.grid, m_config.seedfilter,
                {m_cached_device_mr, &m_cached_pinned_host_mr}, m_copy,
                m_stream, ilogger->cloneWithSuffix("SeedingAlg")),
      m_track_parameter_estimation(
          m_config.track_params_estimation,
          {m_cached_device_mr, &m_cached_pinned_host_mr}, m_copy, m_stream,
          ilogger->cloneWithSuffix("TrackParEstAlg")),
      m_finding(m_config.finding, {m_cached_device_mr, &m_cached_pinned_host_mr},
                m_copy, m_stream,
                ilogger->cloneWithSuffix("TrackFindingAlg")) {

  // Tell the user what device is being used.
  int device = 0;
  CUDA_ERROR_CHECK(cudaGetDevice(&device));
  cudaDeviceProp props;
  CUDA_ERROR_CHECK(cudaGetDeviceProperties(&props, device));
  TRACCC_INFO("Using CUDA device: " << props.name << " [id: " << device
                                    << ", bus: " << props.pciBusID
                                    << ", device: " << props.pciDeviceID << "]");
}

full_chain_service::~full_chain_service() = default;

void full_chain_service::select_device() const {
  if (m_device_id >= 0) {
    CUDA_ERROR_CHECK(cudaSetDevice(m_device_id));
  }
}

bool full_chain_service::is_initialized() const {
  return m_initialized;
}

const std::unordered_map<geometry_id, unsigned int>&
full_chain_service::module_index_map() const {
  return m_module_index_map;
}

vecmem::memory_resource& full_chain_service::cell_memory_resource() const {
  return m_cached_pinned_host_mr;
}

void full_chain_service::initialize() {

  // Every device resource created below has to end up on the configured
  // device.
  select_device();
  m_initialized = false;

  // Read the description of the detector's modules.
  TRACCC_INFO("Reading the detector description from "
              << m_config.detector_file);
  io::read_detector_description(m_det_descr, m_det_cond,
                                m_config.detector_file,
                                m_config.digitization_file,
                                m_config.conditions_file, data_format::json);

  // The design description holds jagged bin-edge arrays, so its device buffer
  // needs a per-element capacity, and has to be resizable.
  std::vector<unsigned int> descr_sizes(m_det_descr.size());
  for (std::size_t i = 0; i < m_det_descr.size(); ++i) {
    const auto this_design = m_det_descr.at(i);
    descr_sizes[i] =
        std::max(static_cast<unsigned int>(this_design.bin_edges_x().size()),
                 static_cast<unsigned int>(this_design.bin_edges_y().size()));
  }
  m_device_det_descr = detector_design_description::buffer(
      descr_sizes, m_device_mr, &(m_host_mr.get()),
      vecmem::data::buffer_type::resizable);
  m_copy.setup(m_device_det_descr)->wait();
  m_copy(vecmem::get_data(m_det_descr), m_device_det_descr)->wait();

  m_device_det_cond = detector_conditions_description::buffer(
      static_cast<detector_conditions_description::buffer::size_type>(
          m_det_cond.size()),
      m_device_mr);
  m_copy.setup(m_device_det_cond)->wait();
  m_copy(vecmem::get_data(m_det_cond), m_device_det_cond)->wait();
  m_stream.synchronize();

  // Fill the map from geometry identifier to module (conditions) index.
  m_module_index_map.clear();
  m_module_index_map.reserve(m_det_cond.geometry_id().size());
  for (unsigned int i = 0; i < m_det_cond.geometry_id().size(); ++i) {
    m_module_index_map[m_det_cond.geometry_id()[i].value()] = i;
  }

  // Read the Detray detector, and copy it to the device.
  io::read_detector(m_detector, m_host_mr.get(), m_config.detector_file,
                    m_config.material_file, m_config.grid_file);
  m_device_detector =
      traccc::buffer_from_host_detector(m_detector, m_device_mr, m_copy);
  m_stream.synchronize();

  // Read the magnetic field, and copy it to the device.
  TRACCC_INFO("Reading the magnetic field from "
              << m_config.magnetic_field_file);
  io::read_magnetic_field(m_host_field, m_config.magnetic_field_file,
                          m_config.magnetic_field_format,
                          logger().cloneWithSuffix("BFieldReader"));
  m_field = make_magnetic_field(m_host_field);

  m_initialized = true;
}

full_chain_service::result full_chain_service::run(
    const edm::silicon_cell_collection::host& cells) const {

  if (!m_initialized) {
    throw std::logic_error(
        "traccc::cuda::full_chain_service::run(): initialize() has not been "
        "called");
  }

  // The CUDA "current device" is a per-thread property, so it has to be set
  // on whichever thread ends up driving the reconstruction.
  select_device();

  // Create a device copy of the input cells.
  edm::silicon_cell_collection::buffer cells_buffer(
      static_cast<unsigned int>(cells.size()), m_cached_device_mr);
  m_copy(vecmem::get_data(cells), cells_buffer)->ignore();

  // Run the clusterization (asynchronously).
  const auto unsorted_measurements =
      m_clusterization(cells_buffer, m_device_det_descr, m_device_det_cond);
  const measurement_sorting_algorithm::output_type measurements =
      m_measurement_sorting(unsorted_measurements);

  // Run the seed finding (asynchronously).
  const spacepoint_formation_algorithm::output_type spacepoints =
      m_spacepoint_formation(m_device_detector, measurements);
  const triplet_seeding_algorithm::output_type seeds = m_seeding(spacepoints);
  const seed_parameter_estimation_algorithm::output_type track_params =
      m_track_parameter_estimation(m_field, measurements, spacepoints, seeds);

  // Run the track finding (asynchronously).
  const finding_algorithm::output_type track_candidates =
      m_finding(m_device_detector, m_field, measurements, track_params);

  // Copy the results back to the host. The tracks' constituent links are
  // indices into the states and the measurements, so all three have to come
  // back for the result to be usable.
  result output{m_host_mr.get()};
  m_copy(track_candidates.tracks, output.tracks.tracks,
         vecmem::copy::type::device_to_host)
      ->wait();
  m_copy(track_candidates.states, output.tracks.states,
         vecmem::copy::type::device_to_host)
      ->wait();
  m_copy(track_candidates.measurements, output.measurements,
         vecmem::copy::type::device_to_host)
      ->wait();

  return output;
}

}  // namespace traccc::cuda
