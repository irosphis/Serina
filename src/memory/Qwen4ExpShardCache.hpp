#pragma once

#include "profile/Profiling.hpp"
#include "utils/EnvUtils.hpp"

#include <string>
#ifdef __linux__
#include <fcntl.h>
#include <unistd.h>
#endif

namespace aila::memory {

// In Serina's pinned 33-shard NF4 layout, shards 12..15 contain only
// experts copied to the GPU/host arenas. Leave the PLE and MTP mappings hot.
inline void AdviseReleasedExpertShards(const std::string& directory) {
#ifdef __linux__
    if (!aila::env::read_flag("SERINA_RELEASE_CACHE", false)) return;
    int advised = 0;
    for (int i = 12; i <= 15; ++i) {
        const auto path = directory + "/model-000" + std::to_string(i) + "-of-00033.safetensors";
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
        if (fd < 0) continue;
        if (::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED) == 0) ++advised;
        ::close(fd);
    }
    AILA_LOG_INFO("[Serina] Advised release of %d expert shard caches", advised);
#else
    (void)directory;
#endif
}

} // namespace aila::memory
