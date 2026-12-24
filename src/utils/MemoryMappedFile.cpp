// MemoryMappedFile.cpp
#include <stdexcept>
#include "MemoryMappedFile.hpp"

#ifdef _WIN32
MemoryMappedFile::MemoryMappedFile(const std::string& filepath) 
    : hFile(INVALID_HANDLE_VALUE), hMapping(NULL), mappedData(nullptr), fileSize(0) 
{
    hFile = CreateFileA(filepath.c_str(), GENERIC_READ, FILE_SHARE_READ, NULL, 
                        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (hFile == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("Cannot open file: " + filepath);
    }

    LARGE_INTEGER size;
    if (!GetFileSizeEx(hFile, &size)) {
        cleanup();
        throw std::runtime_error("Cannot determine file size");
    }
    fileSize = static_cast<size_t>(size.QuadPart);

    if (fileSize == 0) return;

    hMapping = CreateFileMappingA(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (hMapping == NULL) {
        cleanup();
        throw std::runtime_error("Failed to create file mapping");
    }

    mappedData = MapViewOfFile(hMapping, FILE_MAP_READ, 0, 0, 0);
    if (mappedData == nullptr) {
        cleanup();
        throw std::runtime_error("Failed to map file view");
    }
}

MemoryMappedFile::~MemoryMappedFile() {
    cleanup();
}

MemoryMappedFile::MemoryMappedFile(MemoryMappedFile&& other) noexcept 
    : hFile(other.hFile), hMapping(other.hMapping), mappedData(other.mappedData), fileSize(other.fileSize) 
{
    other.hFile = INVALID_HANDLE_VALUE;
    other.hMapping = NULL;
    other.mappedData = nullptr;
    other.fileSize = 0;
}

void MemoryMappedFile::cleanup() noexcept {
    if (mappedData != nullptr) {
        UnmapViewOfFile(mappedData);
        mappedData = nullptr;
    }
    if (hMapping != NULL) {
        CloseHandle(hMapping);
        hMapping = NULL;
    }
    if (hFile != INVALID_HANDLE_VALUE) {
        CloseHandle(hFile);
        hFile = INVALID_HANDLE_VALUE;
    }
}
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>
#include <utility>

MemoryMappedFile::MemoryMappedFile(const std::string& path)
    : mappedData(nullptr), fileSize(0) {
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::system_error(errno, std::generic_category(), path);
    struct stat st{};
    if (fstat(fd, &st) < 0) {
        const int error = errno;
        close(fd);
        throw std::system_error(error, std::generic_category(), path);
    }
    fileSize = st.st_size;
    if (fileSize) {
        mappedData = mmap(nullptr, fileSize, PROT_READ, MAP_PRIVATE, fd, 0);
    }
    const int error = errno;
    close(fd);
    if (mappedData == MAP_FAILED) throw std::system_error(error, std::generic_category(), path);
}

MemoryMappedFile::MemoryMappedFile(MemoryMappedFile&& other) noexcept
    : mappedData(std::exchange(other.mappedData, nullptr)), fileSize(std::exchange(other.fileSize, 0)) {}

MemoryMappedFile::~MemoryMappedFile() {
    if (mappedData) munmap(const_cast<void*>(mappedData), fileSize);
}
#endif
