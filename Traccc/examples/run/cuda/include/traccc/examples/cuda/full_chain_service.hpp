/** TRACCC library, part of the ACTS project (R&D line)
 *
 * (c) 2026 CERN for the benefit of the ACTS project
 *
 * Mozilla Public License Version 2.0
 */

#pragma once

// Project include(s).
#include "traccc/bfield/magnetic_field.hpp"
#include "traccc/clusterization/clustering_config.hpp"
#include "traccc/cuda/clusterization/clusterization_algorithm.hpp"
#include "traccc/cuda/clusterization/measurement_sorting_algorithm.hpp"
#include "traccc/cuda/finding/combinatorial_kalman_filter_algorithm.hpp"
#include "traccc/cuda/seeding/seed_parameter_estimation_algorithm.hpp"
#include "traccc/cuda/seeding/silicon_pixel_spacepoint_formation_algorithm.hpp"
#include "traccc/cuda/seeding/triplet_seeding_algorithm.hpp"
#include "traccc/cuda/utils/stream_wrapper.hpp"
#include "traccc/definitions/primitives.hpp"
#include "traccc/edm/measurement_collection.hpp"
#include "traccc/edm/silicon_cell_collection.hpp"
#include "traccc/edm/track_container.hpp"
#include "traccc/geometry/detector_buffer.hpp"
#include "traccc/geometry/detector_conditions_description.hpp"
#include "traccc/geometry/detector_design_description.hpp"
#include "traccc/geometry/host_detector.hpp"
#include "traccc/io/data_format.hpp"
#include "traccc/seeding/detail/seeding_config.hpp"
#include "traccc/seeding/detail/track_params_estimation_config.hpp"
#include "traccc/utils/messaging.hpp"

// VecMem include(s).
#include <vecmem/memory/binary_page_memory_resource.hpp>
#include <vecmem/memory/cuda/device_memory_resource.hpp>
#include <vecmem/memory/cuda/host_memory_resource.hpp>
#include <vecmem/memory/memory_resource.hpp>
#include <vecmem/utils/cuda/async_copy.hpp>
#include <vecmem/utils/cuda/stream_wrapper.hpp>

// System include(s).
#include <memory>
#include <string>
#include <unordered_map>

namespace traccc::cuda {

/// Self-contained CUDA track reconstruction service
///
/// Where @c traccc::cuda::full_chain_algorithm expects its caller to have read
/// the geometry, the conditions and the magnetic field already, and only hands
/// back the reconstructed track collection, this class owns all of that input
/// itself and returns the full track container together with the measurements
/// that the tracks refer to.
///
/// It is meant for embedding traccc into an external application (an inference
/// server, an experiment framework, ...) that drives the reconstruction event
/// by event and cannot use the command line based example applications.
///
/// @note This class is not thread-safe. It uses a single CUDA stream and
///       cached memory resources for all of its calls, so a given object must
///       not have @c run called on it concurrently. Use one object per thread.
///
class full_chain_service : public messaging {
 public:
  /// @name Type declaration(s)
  /// @{

  /// Clustering algorithm type
  using clustering_algorithm = traccc::cuda::clusterization_algorithm;
  /// Spacepoint formation algorithm type
  using spacepoint_formation_algorithm =
      traccc::cuda::silicon_pixel_spacepoint_formation_algorithm;
  /// Track finding algorithm type
  using finding_algorithm = traccc::cuda::combinatorial_kalman_filter_algorithm;

  /// @}

  /// Configuration of the service
  struct config {
    /// @name Input file(s) describing the detector
    /// @{

    /// The detray geometry description
    std::string detector_file;
    /// The detray material maps. May be empty.
    std::string material_file;
    /// The detray surface grids. May be empty.
    std::string grid_file;
    /// The digitization configuration
    std::string digitization_file;
    /// The detector conditions
    std::string conditions_file;
    /// The magnetic field
    std::string magnetic_field_file;
    /// The format of the magnetic field file
    data_format magnetic_field_format = data_format::binary;

    /// @}

    /// @name Algorithm configuration(s)
    /// @{

    /// Configuration for the clusterization
    clustering_config clustering{256, 16, 8, 256};
    /// Configuration for the seed finding
    seedfinder_config seedfinder{};
    /// Configuration for the spacepoint grid formation
    spacepoint_grid_config grid{seedfinder};
    /// Configuration for the seed filtering
    seedfilter_config seedfilter{};
    /// Configuration for the track parameter estimation
    track_params_estimation_config track_params_estimation{};
    /// Configuration for the track finding
    finding_algorithm::config_type finding{};

    /// @}
  };

  /// The result of reconstructing a single event
  ///
  /// The tracks' constituent links are indices into @c tracks.states and into
  /// @c measurements, so all of them have to be handed back together for the
  /// result to be usable.
  ///
  /// @note @c tracks.measurements (a non-owning view) is deliberately left
  ///       empty; @c measurements is the owning collection that the links
  ///       index into. Set the view from it if you need it, keeping in mind
  ///       that it would not survive a copy of this object.
  ///
  struct result {
    /// Constructor using a memory resource
    explicit result(vecmem::memory_resource& mr) : tracks{mr}, measurements{mr} {}

    /// The reconstructed tracks and their states
    edm::track_container<default_algebra>::host tracks;
    /// The measurements that the tracks refer to
    edm::measurement_collection::host measurements;
  };

  /// Constructor
  ///
  /// @param host_mr   The memory resource for the host side results
  /// @param cfg       The configuration of the service
  /// @param device_id The CUDA device to use. A negative value means the
  ///                  device that is currently selected.
  /// @param ilogger  The logger to use
  ///
  full_chain_service(vecmem::memory_resource& host_mr, config cfg,
                     int device_id = -1,
                     std::unique_ptr<const Logger> ilogger =
                         getDummyLogger().clone());

  /// The service owns a CUDA stream and device buffers, it cannot be copied
  full_chain_service(const full_chain_service&) = delete;
  /// The service owns a CUDA stream and device buffers, it cannot be copied
  full_chain_service& operator=(const full_chain_service&) = delete;

  /// Destructor
  ~full_chain_service();

  /// Read the detector, the conditions and the magnetic field, and upload
  /// them to the device
  ///
  /// Has to be called exactly once, before the first call to @c run. Calling
  /// it again re-loads everything from file.
  ///
  /// @throws std::runtime_error if any of the input files cannot be read
  ///
  void initialize();

  /// Reconstruct the tracks of a single event
  ///
  /// @param cells The cells of the event
  /// @return The reconstructed tracks, their states, and the measurements
  ///         that they refer to
  /// @throws std::logic_error if @c initialize has not been called yet
  ///
  result run(const edm::silicon_cell_collection::host& cells) const;

  /// Get the map from geometry identifier to detector description index
  ///
  /// @c traccc::edm::silicon_cell_collection stores the index of the module
  /// that a cell belongs to, not its geometry identifier. Clients that build
  /// cell collections themselves need this map to make that translation.
  ///
  const std::unordered_map<geometry_id, unsigned int>& module_index_map() const;

  /// Get a (pinned) host memory resource for constructing the input cells
  ///
  /// Filling the input cell collection with this makes its host to device
  /// copy asynchronous.
  ///
  vecmem::memory_resource& cell_memory_resource() const;

  /// Whether @c initialize has been called already
  bool is_initialized() const;

 private:
  /// Make the configured CUDA device the current one
  void select_device() const;

  /// The CUDA device to use
  int m_device_id;
  /// The configuration of the service
  config m_config;

  /// Host memory resource
  std::reference_wrapper<vecmem::memory_resource> m_host_mr;
  /// Pinned host memory resource
  vecmem::cuda::host_memory_resource m_pinned_host_mr;
  /// Cached pinned host memory resource
  mutable vecmem::binary_page_memory_resource m_cached_pinned_host_mr;
  /// (vecmem) CUDA stream, owning the underlying @c cudaStream_t
  vecmem::cuda::stream_wrapper m_vecmem_stream;
  /// (traccc) non-owning view of the CUDA stream
  stream_wrapper m_stream;
  /// Device memory resource
  vecmem::cuda::device_memory_resource m_device_mr;
  /// Device caching memory resource
  mutable vecmem::binary_page_memory_resource m_cached_device_mr;
  /// (Asynchronous) memory copy object
  mutable vecmem::cuda::async_copy m_copy;

  /// @name The detector, as read by @c initialize
  /// @{

  /// Detector design description (the module segmentations)
  detector_design_description::host m_det_descr;
  /// Detector conditions description (module to design map, geometry IDs)
  detector_conditions_description::host m_det_cond;
  /// Detector design description buffer
  detector_design_description::buffer m_device_det_descr;
  /// Detector conditions description buffer
  detector_conditions_description::buffer m_device_det_cond;
  /// Host detector
  host_detector m_detector;
  /// Device detector
  detector_buffer m_device_detector;
  /// The magnetic field, on the host
  magnetic_field m_host_field;
  /// The magnetic field, on the device
  magnetic_field m_field;
  /// Map from geometry identifier to detector description index
  std::unordered_map<geometry_id, unsigned int> m_module_index_map;
  /// Whether @c initialize has run
  bool m_initialized = false;

  /// @}

  /// @name Sub-algorithms used by this chain
  /// @{

  /// Clusterization algorithm
  clustering_algorithm m_clusterization;
  /// Measurement sorting algorithm
  measurement_sorting_algorithm m_measurement_sorting;
  /// Spacepoint formation algorithm
  spacepoint_formation_algorithm m_spacepoint_formation;
  /// Seeding algorithm
  triplet_seeding_algorithm m_seeding;
  /// Track parameter estimation algorithm
  seed_parameter_estimation_algorithm m_track_parameter_estimation;
  /// Track finding algorithm
  finding_algorithm m_finding;

  /// @}

};  // class full_chain_service

}  // namespace traccc::cuda
