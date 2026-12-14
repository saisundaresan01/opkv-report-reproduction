// Mixed OP/Ordered retrieval for one request and layer. Pool admission stays
// with the caller so later rows see every preceding row's evictions.
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace py = pybind11;
using TokenMatrix = py::array_t<int64_t, py::array::c_style>;

static py::tuple plan(const TokenMatrix& tokens, const py::list& entries,
                      int start, int count, const std::vector<int>& selected,
                      int history, double ratio, bool aggregate, bool full,
                      const py::object& owner, const py::dict& resident,
                      const py::object& page_type) {
    auto matrix = tokens.unchecked<2>();
    const int capacity = matrix.shape(0), block = matrix.shape(1);
    if (history < 0 || capacity < 1 || block < 1 || block > 32 ||
        count < 0 || count > capacity || start < 0 || start >= capacity ||
        py::len(entries) != static_cast<size_t>(capacity) || !(ratio > 0 && ratio <= 1) ||
        (!aggregate && (count || full)))
        throw py::value_error("invalid mixed retrieval metadata");

    std::vector<uint8_t> remaining(history, 0);
    for (int id : selected) {
        if (id < 0 || id >= history || remaining[id])
            throw py::value_error("invalid or repeated selected ID");
        remaining[id] = 1;
    }

    const int threshold = static_cast<int>(std::ceil(ratio * block));
    const int op_threshold = full ? 1 : threshold;
    auto matched = [&](int row) {
        uint32_t mask = 0;
        for (int j = 0; j < block; ++j) {
            int64_t id = matrix(row, j);
            if (id == -1) break;
            if (id < 0 || id >= history)
                throw py::value_error("page token outside canonical history");
            if (remaining[id]) mask |= uint32_t(1) << j;
        }
        return mask;
    };
    std::array<std::vector<int>, 2> candidates;
    for (int i = 0; i < count; ++i) {
        const int row = (start + i) % capacity;
        if (__builtin_popcount(matched(row)) < op_threshold) continue;
        auto pid = entries[row].attr("page_id");
        candidates[resident.contains(py::make_tuple(owner, pid)) ? 0 : 1].push_back(row);
    }

    py::list pages, masks, residual;
    auto emit = [&](const py::object& id, const py::tuple& ids, int tier, uint32_t bits) {
        py::tuple mask(py::len(ids));
        for (size_t j = 0; j < py::len(ids); ++j)
            mask[j] = py::bool_(bits & (uint32_t(1) << j));
        masks.append(mask);
        pages.append(page_type(id, ids, tier == 0 ? "gpu" : "cpu"));
    };
    for (int tier = 0; tier < 2; ++tier) {
        for (int row : candidates[tier]) {
            const auto bits = matched(row);
            if (__builtin_popcount(bits) < op_threshold) continue;
            auto page = entries[row];
            emit(page.attr("page_id"), page.attr("tokens"), tier, bits);
            for (int j = 0; j < block; ++j)
                if (bits & (uint32_t(1) << j)) remaining[matrix(row, j)] = 0;
        }
    }

    struct OrderedHit { int first; uint32_t mask; };
    std::array<std::vector<OrderedHit>, 2> ordered;
    py::list chunk;
    for (int first = 0; first < history; first += block) {
        const int width = std::min(block, history - first);
        uint32_t bits = 0;
        for (int j = 0; j < width; ++j)
            if (remaining[first+j]) bits |= uint32_t(1) << j;
        if (!bits) continue;
        if (__builtin_popcount(bits) >= (aggregate ? threshold : 1)) {
            auto key = py::make_tuple(owner, -1 - first/block);
            ordered[resident.contains(key) ? 0 : 1].push_back({first, bits});
        } else {
            for (int j = 0; j < width; ++j) {
                if (!(bits & (uint32_t(1) << j))) continue;
                chunk.append(first+j);
                if (py::len(chunk) == static_cast<size_t>(block)) {
                    residual.append(py::tuple(chunk));
                    chunk = py::list();
                }
            }
        }
    }
    if (py::len(chunk)) residual.append(py::tuple(chunk));
    for (int tier = 0; tier < 2; ++tier) {
        for (auto hit : ordered[tier]) {
            int width = std::min(block, history - hit.first);
            py::tuple ids(width);
            for (int j = 0; j < width; ++j) ids[j] = hit.first + j;
            emit(py::int_(-1 - hit.first/block), ids, tier, hit.mask);
        }
    }
    return py::make_tuple(py::tuple(pages), py::tuple(masks), py::tuple(residual));
}

PYBIND11_MODULE(_opkv_retrieval, m) {
    m.def("plan", &plan, py::arg("tokens").noconvert(), py::arg("entries"),
          py::arg("start"), py::arg("count"), py::arg("selected"), py::arg("history"),
          py::arg("ratio"), py::arg("aggregate"), py::arg("full"), py::arg("owner"),
          py::arg("resident"), py::arg("page_type"));
}
