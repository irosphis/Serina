#pragma once
#include <string>
#include <vector>
#include <cstdint>
#include <string_view>

namespace aila {
namespace utils {

// Check for a data URI.
bool is_data_uri(const std::string& str);

// Parse a data URI such as data:image/png;base64,iVBORw0KGg...
// Return the media suffix and the decoded bytes.
bool parse_data_uri(const std::string& uri, std::string& out_format, std::vector<uint8_t>& out_data);

// Decode Base64, ignoring whitespace and accepting '=' padding.
std::vector<uint8_t> decode_base64(const std::string_view& base64_str);

} // namespace utils
} // namespace aila
