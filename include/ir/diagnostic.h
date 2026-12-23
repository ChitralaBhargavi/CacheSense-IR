#ifndef CACHESENSE_IR_DIAGNOSTIC_H
#define CACHESENSE_IR_DIAGNOSTIC_H

#include <stdexcept>
#include <string>

namespace cachesense
{
namespace ir
{
class ValidationError : public std::runtime_error
{
public:
    explicit ValidationError(const std::string& message)
        : std::runtime_error(message)
    {
    }
};
}
}

#endif
