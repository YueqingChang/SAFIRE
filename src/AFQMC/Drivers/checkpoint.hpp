////////////////////////////////////////////////////////////////////////////////
// This file is distributed under the Apache License, Version 2.0 License.
// See LICENSE file in top directory for details.
//
// Copyright (c) 2021-2025 The Simons Foundation, Inc.
//
// You may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
////////////////////////////////////////////////////////////////////////////////

#pragma once

#include <filesystem>
#include <map>
#include <set>
#include <string>
#include <vector>

#include <hdf5.h>

#include "nda/h5.hpp"

#include "AFQMC/config.h"
#include "AFQMC/Walkers/WalkerIO.hpp"
#include "utilities/check.hpp"
#include "utilities/mpi_context.h"

namespace sfqmc::afqmc {

/// A checkpoint, in the layout of the AFQMCDriver checkpoints before 1.0: the group `AFQMCDriver` with
/// `DriverInts` = {stage, step, number of systems} and `DriverReals` = the Eshift of every system, the walkers of
/// system 0 in `Walkers/WalkerSet` (dumpToHDF5), and `Results/{paths,nbins}`, the number of bins every series of the
/// results file held when the checkpoint was taken. `step` is the first step of `stage` still to run; a stage that
/// has run all its steps continues with the next one.
struct CheckpointData {
  int stage{};
  int step{};
  std::vector<RealType> Eshift{};
};

namespace detail {

inline std::vector<hsize_t> extent(h5::dataset const& d) {
  h5::dataspace space = H5Dget_space(d);
  std::vector<hsize_t> dims(H5Sget_simple_extent_ndims(space));
  H5Sget_simple_extent_dims(space, dims.data(), nullptr);
  return dims;
}

/// f(path, dataset) for every "bins" dataset below g, path relative to the file root.
template<typename F>
void for_each_bins(h5::group const& g, std::string const& path, F&& f) {
  if(g.has_dataset("bins")) {
    h5::dataset d = g.open_dataset("bins");
    f(path, d);
  }
  for(auto const& name : g.get_all_subgroup_names()) {
    for_each_bins(g.open_group(name), path + "/" + name, f);
  }
}

} // namespace detail

/// Writes a checkpoint to `path`, through `path`.tmp and a rename, so that a crash never leaves a broken one.
/// Collective; the root writes. The results file has to be up to date (Estimators::write) before.
template<class WalkerSet>
void write_checkpoint(utils::mpi_context_t<boost::mpi3::communicator>& mpi, std::string const& path,
                      CheckpointData const& data, WalkerSet& wset, std::string const& results_file) {
  std::string const tmp = path + ".tmp";
  {
    h5::file f = mpi.comm.root() ? h5::file(tmp, 'w') : h5::file();
    if(mpi.comm.root()) {
      h5::group root(f);
      h5::group driver = root.create_group("AFQMCDriver");
      h5::h5_write(driver, "DriverInts", std::vector<int>{data.stage, data.step, int(data.Eshift.size())});
      h5::h5_write(driver, "DriverReals", data.Eshift);

      std::vector<std::string> paths;
      std::vector<long> nbins;
      if(std::filesystem::exists(results_file)) {
        h5::file results(results_file, 'r');
        detail::for_each_bins(h5::group(results), "", [&](std::string const& p, h5::dataset const& d) {
          paths.push_back(p);
          nbins.push_back(long(detail::extent(d)[0]));
        });
      }
      h5::group res = root.create_group("Results");
      if(!paths.empty()) {
        h5::h5_write(res, "paths", paths);
        h5::h5_write(res, "nbins", nbins);
      }
    }
    dumpToHDF5(wset, f);
  }
  if(mpi.comm.root()) {
    std::filesystem::rename(tmp, path);
  }
  mpi.comm.barrier();
}

/// Reads the driver data of a checkpoint (every rank).
inline CheckpointData read_checkpoint(std::string const& path) {
  utils::check(std::filesystem::exists(path), "\"hdf_read_file\": there is no checkpoint '{}'.", path);
  h5::file f(path, 'r');
  h5::group root(f);
  utils::check(root.has_subgroup("AFQMCDriver") && root.has_subgroup("Walkers"),
               "\"hdf_read_file\": '{}' is not a checkpoint (no AFQMCDriver or Walkers group).", path);
  h5::group driver = root.open_group("AFQMCDriver");
  std::vector<int> ints;
  CheckpointData data;
  h5::h5_read(driver, "DriverInts", ints);
  h5::h5_read(driver, "DriverReals", data.Eshift);
  utils::check(ints.size() == 3 && int(data.Eshift.size()) == ints[2], "'{}': malformed AFQMCDriver group.", path);
  data.stage = ints[0];
  data.step  = ints[1];
  return data;
}

/// Cuts every series of the results file back to the number of bins it held at the checkpoint, so that a restart
/// neither repeats nor loses a bin. Root only.
inline void truncate_results(std::string const& checkpoint, std::string const& results_file) {
  std::map<std::string, long> keep;
  {
    h5::file f(checkpoint, 'r');
    h5::group res = h5::group(f).open_group("Results");
    if(res.has_dataset("paths")) {
      std::vector<std::string> paths;
      std::vector<long> nbins;
      h5::h5_read(res, "paths", paths);
      h5::h5_read(res, "nbins", nbins);
      for(std::size_t i = 0; i < paths.size(); ++i) {
        keep[paths[i]] = nbins[i];
      }
    }
  }
  if(!std::filesystem::exists(results_file)) {
    utils::check(keep.empty(), "The checkpoint records {} results series, but '{}' is missing.", keep.size(),
                 results_file);
    return;
  }
  std::set<std::string> seen;
  h5::file f(results_file, 'a');
  detail::for_each_bins(h5::group(f), "", [&](std::string const& p, h5::dataset const& d) {
    auto dims    = detail::extent(d);
    long const n = keep.contains(p) ? keep.at(p) : 0;
    utils::check(long(dims[0]) >= n, "'{}' holds {} bins of {}, fewer than the {} of the checkpoint.", results_file,
                 dims[0], p, n);
    if(long(dims[0]) > n) {
      dims[0] = n;
      utils::check(H5Dset_extent(d, dims.data()) >= 0, "H5Dset_extent failed on {}", p);
    }
    seen.insert(p);
  });
  for(auto const& [p, n] : keep) {
    utils::check(seen.contains(p), "'{}' has lost the series {} recorded in the checkpoint.", results_file, p);
  }
}

} // namespace sfqmc::afqmc
