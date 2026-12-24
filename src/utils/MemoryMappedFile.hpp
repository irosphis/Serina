// MemoryMappedFile.hpp
#pragma once

#ifdef _WIN32
#include <windows.h>
#endif
#include <string>
#include <cstdint>
#include <iostream>

class MemoryMappedFile {
private:
#ifdef _WIN32
    HANDLE hFile;
    HANDLE hMapping;
#endif
    const void* mappedData;
    size_t fileSize;

    void cleanup() noexcept;

public:
    explicit MemoryMappedFile(const std::string& filepath);
    ~MemoryMappedFile();

    // Mappings are movable and have a single owner.
    MemoryMappedFile(const MemoryMappedFile&) = delete;
    MemoryMappedFile& operator=(const MemoryMappedFile&) = delete;
    MemoryMappedFile(MemoryMappedFile&& other) noexcept;

    const uint8_t* data() const { return static_cast<const uint8_t*>(mappedData); }
    size_t size() const { return fileSize; }
};