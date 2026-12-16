// This file is part of tad-mctc.
//
// SPDX-Identifier: Apache-2.0
// Copyright (C) 2024 Grimme Group
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// OpenMP-parallel equivalent of the per-candidate filter-and-compact body
// in `tad_mctc.neighbor.list._atom_pairs_within_thresholds` (the
// `kernel.compute` -> `keep` -> `nonzero` -> two fancy-index gathers
// sequence). See `_native.py`'s module docstring for why this exists, why
// it is optional, and exactly what output it must reproduce.
//
// The search runs in two passes over the candidate tile pairs:
//
// 1. Compute the distances of every candidate and record, for every row of
//    tile A and every threshold, which columns of tile B are within it, as
//    a bit mask (the row's "hit mask"). The set bits count the candidate's
//    pairs, and a prefix sum over the counts gives each candidate its first
//    slot in the output.
// 2. Read the hit masks and write every candidate's pairs straight into its
//    slots of the final tensors.
//
// Because every candidate knows its slots, the output order does not depend
// on which thread handled a candidate, so both passes can balance their
// work dynamically. Writing straight into the final tensors needs no
// per-thread buffers, and the second pass computes no distances. The hit
// masks take one bit per row, column and threshold, 128 bytes per candidate
// and threshold for tiles of 32 atoms, which is less than a tenth of the
// memory of the pairs they describe in dense and in periodic systems.
//
// The build turns fast math and floating-point contraction off
// (`-fno-fast-math -ffp-contract=off`), so that the compiler evaluates every
// squared distance exactly as `squared_norm` writes it: the box skip then
// drops only pairs the exact test would drop too, and the distances match
// the Python path's. Intel's `icpx` enables fast math by default, and under
// it `-ffp-contract=off` alone does not stop multiply-adds.
//
// The search writes every byte of its large buffers (the hit masks and the
// output) once. On Linux, it asks for huge pages for them, which spares
// most of the kernel's page faults on that first write (see
// `request_huge_pages`).
//
// An optional per-atom `anchor` mask drops every pair without an anchor
// atom. A periodic search passes the primary-cell atoms of its ghost pool,
// so pairs of two periodic images never reach the output.
//
// A second kernel, `triangles_cpu`, decodes the triangles of a triangle
// index (`tad_mctc.neighbor.triangles`) for a three-body term; see the
// comment above `decode_triangles`.

#include <ATen/Dispatch.h>
#include <ATen/Parallel.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <tuple>
#include <type_traits>
#include <vector>

#include <omp.h>

#ifdef __linux__
#include <sys/mman.h>
#endif

namespace {

// Candidates handed to a thread at a time. Neighbouring candidates differ a
// lot in cost (a dense core against a sparse surface), so the passes
// schedule dynamically; a small chunk keeps the threads balanced, and 16
// candidates are enough work to make the scheduling overhead negligible.
constexpr int64_t kCandidatesPerChunk = 16;

// `dx * dx + dy * dy + dz * dz`, the one formula for every squared
// distance in the scan. A pair's distance and an atom's distance to a
// tile's bounding box both go through it, so they round the same way:
// the box distance of an atom can then never exceed its computed distance
// to any atom in that box, and skipping by the box drops only pairs that
// the exact test would drop too.
template <typename scalar_t>
inline scalar_t squared_norm(scalar_t dx, scalar_t dy, scalar_t dz) {
  return dx * dx + dy * dy + dz * dz;
}

// Squared distance from a point to an axis-aligned box, zero inside it.
template <typename scalar_t>
inline scalar_t squared_distance_to_box(
  const scalar_t *lo,
  const scalar_t *hi,
  scalar_t x,
  scalar_t y,
  scalar_t z
) {
  const scalar_t gap_x =
    std::max<scalar_t>(lo[0] - x, 0) + std::max<scalar_t>(x - hi[0], 0);
  const scalar_t gap_y =
    std::max<scalar_t>(lo[1] - y, 0) + std::max<scalar_t>(y - hi[1], 0);
  const scalar_t gap_z =
    std::max<scalar_t>(lo[2] - z, 0) + std::max<scalar_t>(z - hi[2], 0);
  return squared_norm(gap_x, gap_y, gap_z);
}

// The coordinates of every tile, packed so that the x (y, z) coordinates
// of one tile's slots are contiguous, and the bounding box of its real
// atoms. Built from the same positions the distances are computed from,
// which matters for a batched search: its `Tiles` were built on shifted
// coordinates.
template <typename scalar_t> struct TileGeometry {
    int64_t tile_width;
    std::vector<scalar_t> xyz; // (ntile, 3, tile_width)
    std::vector<scalar_t> lo;  // (ntile, 3)
    std::vector<scalar_t> hi;  // (ntile, 3)

    const scalar_t *x(int64_t t) const {
      return xyz.data() + t * 3 * tile_width;
    }
    const scalar_t *y(int64_t t) const { return x(t) + tile_width; }
    const scalar_t *z(int64_t t) const { return x(t) + 2 * tile_width; }
    const scalar_t *box_lo(int64_t t) const { return lo.data() + t * 3; }
    const scalar_t *box_hi(int64_t t) const { return hi.data() + t * 3; }
};

template <typename scalar_t>
TileGeometry<scalar_t> pack_tiles(
  const int64_t *index_ptr,
  const bool *valid_ptr,
  const scalar_t *pos_ptr,
  int64_t ntile,
  int64_t tile_width,
  int nthreads
) {
  TileGeometry<scalar_t> geometry{
    tile_width,
    std::vector<scalar_t>(static_cast<size_t>(ntile * 3 * tile_width)),
    std::vector<scalar_t>(static_cast<size_t>(ntile * 3)),
    std::vector<scalar_t>(static_cast<size_t>(ntile * 3)),
  };

#pragma omp parallel for num_threads(nthreads) schedule(static)
  for (int64_t t = 0; t < ntile; ++t) {
    scalar_t *xyz = geometry.xyz.data() + t * 3 * tile_width;
    scalar_t *lo = geometry.lo.data() + t * 3;
    scalar_t *hi = geometry.hi.data() + t * 3;
    for (int axis = 0; axis < 3; ++axis) {
      lo[axis] = std::numeric_limits<scalar_t>::max();
      hi[axis] = std::numeric_limits<scalar_t>::lowest();
    }

    // Padded slots repeat the tile's first atom (see `Tiles.index`), so
    // they hold real coordinates; `valid` keeps them out of the box.
    for (int64_t slot = 0; slot < tile_width; ++slot) {
      const int64_t atom = index_ptr[t * tile_width + slot];
      const bool real = valid_ptr[t * tile_width + slot];
      for (int axis = 0; axis < 3; ++axis) {
        const scalar_t value = pos_ptr[atom * 3 + axis];
        xyz[axis * tile_width + slot] = value;
        if (real) {
          lo[axis] = std::min(lo[axis], value);
          hi[axis] = std::max(hi[axis], value);
        }
      }
    }
  }
  return geometry;
}

// Buffers at least this large are advised to use huge pages. glibc serves
// every allocation above 32 MB from its own `mmap`, so the advice ends with
// the buffer and never reaches memory that other code allocates later.
constexpr size_t kMinHugePageBuffer = size_t{64} << 20;

// Asks Linux to back the 2 MB-aligned interior of a freshly allocated
// buffer with huge pages. With 4 KB pages, the page faults of the first
// write to the output cost about a third of a single-threaded search; one
// 2 MB page takes the place of 512 of them. The advice covers only this
// buffer's own pages, and changes nothing where transparent huge pages
// are off or on other systems.
inline void request_huge_pages(void *data, size_t n_bytes) {
#ifdef MADV_HUGEPAGE
  if (n_bytes < kMinHugePageBuffer) { return; }
  constexpr uintptr_t kHugePage = uintptr_t{2} << 20;
  const auto first = reinterpret_cast<uintptr_t>(data);
  const uintptr_t begin = (first + kHugePage - 1) & ~(kHugePage - 1);
  const uintptr_t end = (first + n_bytes) & ~(kHugePage - 1);
  // Advice only: if the kernel refuses it, the buffer keeps 4 KB pages.
  madvise(reinterpret_cast<void *>(begin), end - begin, MADV_HUGEPAGE);
#else
  static_cast<void>(data);
  static_cast<void>(n_bytes);
#endif
}

// One word of a hit mask. A row of tile A takes `ceil(tile_width / 32)`
// words: bit `col % kBitsPerWord` of word `col / kBitsPerWord` is set if the
// row pairs with column `col` of tile B.
using MaskWord = uint32_t;
constexpr int64_t kBitsPerWord = 32;

// `bit` if `keep`, otherwise zero, without a branch.
inline MaskWord bit_if(bool keep, MaskWord bit) {
  return bit & (MaskWord{0} - static_cast<MaskWord>(keep));
}

// The number of set bits, and the position of the lowest set bit of a
// nonzero word. GCC, Clang and Intel's `icpx` all provide these builtins.
inline int64_t count_bits(MaskWord word) { return __builtin_popcount(word); }
inline int64_t lowest_bit(MaskWord word) { return __builtin_ctz(word); }

// The hit masks of every candidate, threshold and row of tile A, row after
// row, `n_words` words per row.
struct HitMasks {
    int64_t n_thresholds;
    int64_t tile_width;
    int64_t n_words;
    std::unique_ptr<MaskWord[]> words;

    HitMasks(int64_t n_candidates, int64_t n_thresholds, int64_t tile_width)
      : n_thresholds(n_thresholds), tile_width(tile_width),
        n_words((tile_width + kBitsPerWord - 1) / kBitsPerWord),
        // Not initialised: pass 1 writes every word.
        words(new MaskWord[static_cast<size_t>(
          n_candidates * n_thresholds * tile_width * n_words
        )]) {
      request_huge_pages(
        words.get(),
        static_cast<size_t>(
          n_candidates * n_thresholds * tile_width * n_words
        ) *
          sizeof(MaskWord)
      );
    }

    // The masks of candidate `c` for threshold `k`, from its first row on.
    MaskWord *rows(int64_t c, int64_t k) const {
      return words.get() + (c * n_thresholds + k) * tile_width * n_words;
    }
};

// One thread's working space for a candidate: the columns of tile B that
// can pair with tile A, compacted in ascending column order, and the
// squared distances of the current row to them.
template <typename scalar_t> struct RowScratch {
    std::vector<int64_t> near_col;
    std::vector<uint8_t> near_is_anchor;
    std::vector<MaskWord> near_bit;  // the column's bit in its mask word
    std::vector<int64_t> word_start; // first near column of each mask word
    std::vector<scalar_t> near_x;
    std::vector<scalar_t> near_y;
    std::vector<scalar_t> near_z;
    std::vector<scalar_t> distance_sq;

    RowScratch(int64_t tile_width, int64_t n_words)
      : near_col(static_cast<size_t>(tile_width)),
        near_is_anchor(static_cast<size_t>(tile_width)),
        near_bit(static_cast<size_t>(tile_width)),
        word_start(static_cast<size_t>(n_words + 1)),
        near_x(static_cast<size_t>(tile_width)),
        near_y(static_cast<size_t>(tile_width)),
        near_z(static_cast<size_t>(tile_width)),
        distance_sq(static_cast<size_t>(tile_width)) {}
};

// The row of one candidate currently visited, see `for_each_row`: its slot
// in tile A, whether every near column passes the anchor filter (either this
// row is an anchor or every near column in tile B is), and the range
// `[first, n_near)` of near columns it can pair with.
struct Row {
    int64_t slot;
    bool anchors_satisfied;
    int64_t first;
    int64_t n_near;
};

// Everything both passes read: the tiles, the candidate tile pairs, the
// anchor mask and the thresholds.
template <typename scalar_t> struct CandidateSearch {
    const int64_t *index_ptr;
    const bool *valid_ptr;
    const int64_t *tile_a_ptr;
    const int64_t *tile_b_ptr;
    const TileGeometry<scalar_t> &geometry;
    const bool *anchor_ptr; // `nullptr` keeps every pair
    int64_t tile_width;
    int64_t n_words; // hit mask words per row
    const std::vector<scalar_t> &thresholds_sq;
    scalar_t max_threshold_sq;

    // Calls `on_row(row)` for every row of candidate `c` that can pair
    // with tile B, once `scratch.distance_sq[row.first, row.n_near)` holds
    // the row's squared distances to the near columns.
    template <typename OnRow>
    void for_each_row(
      int64_t c,
      RowScratch<scalar_t> &scratch,
      OnRow &&on_row
    ) const {
      const int64_t a = tile_a_ptr[c];
      const int64_t b = tile_b_ptr[c];
      const int64_t *index_a = index_ptr + a * tile_width;
      const int64_t *index_b = index_ptr + b * tile_width;
      const bool *valid_a = valid_ptr + a * tile_width;
      const bool *valid_b = valid_ptr + b * tile_width;
      const scalar_t *x_a = geometry.x(a), *y_a = geometry.y(a),
                     *z_a = geometry.z(a);
      const scalar_t *x_b = geometry.x(b), *y_b = geometry.y(b),
                     *z_b = geometry.z(b);

      // Skip padded slots, and atoms farther from tile A's box than the
      // largest threshold: those are farther than that from every atom
      // of tile A. Track whether any/all near columns are anchors so
      // non-anchor rows can skip early or bypass per-column anchor checks.
      const bool has_anchor = anchor_ptr != nullptr;
      int64_t n_near = 0;
      bool any_near_anchor = !has_anchor;
      bool all_near_anchor = true;
      for (int64_t col = 0; col < tile_width; ++col) {
        if (!valid_b[col]) { continue; }
        const scalar_t to_box_a = squared_distance_to_box(
          geometry.box_lo(a), geometry.box_hi(a), x_b[col], y_b[col], z_b[col]
        );
        if (to_box_a > max_threshold_sq) { continue; }

        const auto q = static_cast<size_t>(n_near);
        scratch.near_col[q] = col;
        if (has_anchor) {
          const bool col_anchor = anchor_ptr[index_b[col]];
          scratch.near_is_anchor[q] = static_cast<uint8_t>(col_anchor);
          any_near_anchor |= col_anchor;
          all_near_anchor &= col_anchor;
        }
        scratch.near_bit[q] = MaskWord{1} << (col % kBitsPerWord);
        scratch.near_x[q] = x_b[col];
        scratch.near_y[q] = y_b[col];
        scratch.near_z[q] = z_b[col];
        ++n_near;
      }
      if (n_near == 0) { return; }

      // The near columns ascend, so those of one mask word are contiguous:
      // word `w` holds the near columns `[word_start[w], word_start[w + 1])`.
      int64_t q = 0;
      for (int64_t w = 0; w <= n_words; ++w) {
        while (q < n_near &&
               scratch.near_col[static_cast<size_t>(q)] < w * kBitsPerWord) {
          ++q;
        }
        scratch.word_start[static_cast<size_t>(w)] = q;
      }

      for (int64_t row = 0; row < tile_width; ++row) {
        if (!valid_a[row]) { continue; }
        const bool is_anchor = !has_anchor || anchor_ptr[index_a[row]];
        if (!is_anchor && !any_near_anchor) { continue; }

        const scalar_t to_box_b = squared_distance_to_box(
          geometry.box_lo(b), geometry.box_hi(b), x_a[row], y_a[row], z_a[row]
        );
        if (to_box_b > max_threshold_sq) { continue; }

        // Same-tile candidate: strict upper triangle only (`row < col`),
        // matching `list.py`'s `strict_upper_triangle` -- this excludes
        // self-pairs and, since both sides are the same atom set, avoids
        // listing both (i, j) and (j, i).
        int64_t first = 0;
        if (a == b) {
          while (first < n_near &&
                 scratch.near_col[static_cast<size_t>(first)] <= row) {
            ++first;
          }
          if (first == n_near) { continue; }
        }

        // Accumulated in `scalar_t`, matching the Python reference
        // exactly: a pair almost exactly at the threshold can land on
        // either side of it depending on the precision of its distance.
        for (int64_t q = first; q < n_near; ++q) {
          const auto u = static_cast<size_t>(q);
          scratch.distance_sq[u] = squared_norm(
            x_a[row] - scratch.near_x[u],
            y_a[row] - scratch.near_y[u],
            z_a[row] - scratch.near_z[u]
          );
        }

        on_row(Row{row, is_anchor || all_near_anchor, first, n_near});
      }
    }

    // Whether the current row's distance to near column `q` is within
    // `threshold_sq`.
    static bool within(
      const RowScratch<scalar_t> &scratch,
      int64_t q,
      scalar_t threshold_sq
    ) {
      return scratch.distance_sq[static_cast<size_t>(q)] <= threshold_sq;
    }

    // Writes the hit mask of `row` for `threshold_sq` to `mask` and returns
    // its number of pairs. A pair needs at least one anchor atom, so the
    // partner's cached anchor flag is read only when neither the row nor all
    // near columns are anchors. Both loops are branch-free, so they vectorise.
    int64_t hit_mask(
      const Row &row,
      const RowScratch<scalar_t> &scratch,
      scalar_t threshold_sq,
      MaskWord *mask
    ) const {
      int64_t n_pairs = 0;
      for (int64_t w = 0; w < n_words; ++w) {
        const int64_t begin =
          std::max(row.first, scratch.word_start[static_cast<size_t>(w)]);
        const int64_t end = scratch.word_start[static_cast<size_t>(w + 1)];
        MaskWord word = 0;
        if (row.anchors_satisfied) {
          for (int64_t q = begin; q < end; ++q) {
            const bool keep = within(scratch, q, threshold_sq);
            word |= bit_if(keep, scratch.near_bit[static_cast<size_t>(q)]);
          }
        } else {
          for (int64_t q = begin; q < end; ++q) {
            const bool keep =
              within(scratch, q, threshold_sq) &
              static_cast<bool>(scratch.near_is_anchor[static_cast<size_t>(q)]);
            word |= bit_if(keep, scratch.near_bit[static_cast<size_t>(q)]);
          }
        }
        mask[w] = word;
        n_pairs += count_bits(word);
      }
      return n_pairs;
    }
};

// Pass 1: the hit masks of every candidate, and per threshold the offsets
// of its pairs, from a prefix sum over their numbers: `offsets[k][c]` is
// the first slot of candidate `c` in the list of threshold `k`, and
// `offsets[k][n_candidates]` is that list's number of pairs.
template <typename scalar_t>
std::vector<std::vector<int64_t>> record_hit_masks(
  const CandidateSearch<scalar_t> &search,
  int64_t n_candidates,
  int nthreads,
  HitMasks &masks
) {
  const size_t n_thresholds = search.thresholds_sq.size();
  std::vector<std::vector<int64_t>> offsets(
    n_thresholds, std::vector<int64_t>(static_cast<size_t>(n_candidates + 1))
  );
  const int64_t words_per_candidate =
    masks.n_thresholds * masks.tile_width * masks.n_words;

#pragma omp parallel num_threads(nthreads)
  {
    RowScratch<scalar_t> scratch(search.tile_width, search.n_words);
    std::vector<int64_t> counts(n_thresholds);

#pragma omp for schedule(dynamic, kCandidatesPerChunk)
    for (int64_t c = 0; c < n_candidates; ++c) {
      std::fill(counts.begin(), counts.end(), 0);
      // Rows that `for_each_row` skips have no pairs.
      std::fill_n(masks.rows(c, 0), words_per_candidate, MaskWord{0});
      search.for_each_row(c, scratch, [&](const Row &row) {
        for (size_t k = 0; k < n_thresholds; ++k) {
          MaskWord *mask =
            masks.rows(c, static_cast<int64_t>(k)) + row.slot * masks.n_words;
          counts[k] +=
            search.hit_mask(row, scratch, search.thresholds_sq[k], mask);
        }
      });
      for (size_t k = 0; k < n_thresholds; ++k) {
        offsets[k][static_cast<size_t>(c + 1)] = counts[k];
      }
    }
  }

  for (auto &offsets_k : offsets) {
    std::partial_sum(offsets_k.begin(), offsets_k.end(), offsets_k.begin());
  }
  return offsets;
}

// Calls `emit(col, slot)` for each set bit in `row_mask[0..n_words)` while
// `slot < stop`, advancing `slot` after each emitted pair.
template <typename Emit>
inline void for_each_row_hit(
  const MaskWord *row_mask,
  int64_t n_words,
  int64_t &slot,
  int64_t stop,
  Emit &&emit
) {
  for (int64_t w = 0; w < n_words && slot < stop; ++w) {
    MaskWord word = row_mask[w];
    const int64_t base_col = w * kBitsPerWord;
    while (word != 0 && slot < stop) {
      const int64_t col = base_col + lowest_bit(word);
      word &= word - 1; // clears the lowest set bit
      emit(col, slot);
      ++slot;
    }
  }
}

// Writes `other - anchor` for a 3-vector of integer lattice shifts. Unsigned
// subtraction avoids signed-integer-overflow UB in C++ while matching PyTorch
// wrap-around semantics.
template <typename shift_t>
inline void
  write_shift_diff(shift_t *dst, const shift_t *other, const shift_t *anchor) {
  using unsigned_t = std::make_unsigned_t<shift_t>;
  dst[0] = static_cast<shift_t>(
    static_cast<unsigned_t>(other[0]) - static_cast<unsigned_t>(anchor[0])
  );
  dst[1] = static_cast<shift_t>(
    static_cast<unsigned_t>(other[1]) - static_cast<unsigned_t>(anchor[1])
  );
  dst[2] = static_cast<shift_t>(
    static_cast<unsigned_t>(other[2]) - static_cast<unsigned_t>(anchor[2])
  );
}

// Pass-2 OpenMP driver shared by `write_pairs` and `write_remapped_pairs`:
// visits every candidate row that has at least one hit bit set, in row order
// per threshold, stopping once `slot == stop` (truncating to fixed capacity).
template <typename scalar_t, typename OnRow>
void for_each_write_row(
  const CandidateSearch<scalar_t> &search,
  const HitMasks &masks,
  int64_t n_candidates,
  int nthreads,
  const std::vector<std::vector<int64_t>> &offsets,
  const std::vector<int64_t> &length,
  OnRow &&on_row
) {
  const size_t n_thresholds = offsets.size();
  const int64_t tile_width = masks.tile_width;
  const int64_t n_words = masks.n_words;

#pragma omp parallel for num_threads(nthreads)                                 \
  schedule(dynamic, kCandidatesPerChunk)
  for (int64_t c = 0; c < n_candidates; ++c) {
    const int64_t *index_a =
      search.index_ptr + search.tile_a_ptr[c] * tile_width;
    const int64_t *index_b =
      search.index_ptr + search.tile_b_ptr[c] * tile_width;

    for (size_t k = 0; k < n_thresholds; ++k) {
      int64_t slot = offsets[k][static_cast<size_t>(c)];
      const int64_t stop =
        std::min(offsets[k][static_cast<size_t>(c + 1)], length[k]);
      if (slot >= stop) { continue; }

      const MaskWord *mask = masks.rows(c, static_cast<int64_t>(k));
      for (int64_t row = 0; row < tile_width && slot < stop; ++row) {
        const MaskWord *row_mask = mask + row * n_words;
        MaskWord any_hit = 0;
        for (int64_t w = 0; w < n_words; ++w) {
          any_hit |= row_mask[w];
        }
        if (any_hit == 0) { continue; }

        on_row(k, index_a, index_b, row, row_mask, slot, stop);
      }
    }
  }
}

// Pass 2: every candidate writes the pairs of its hit masks into its slots
// of `idx_i` and `idx_j` (one tensor per threshold), in row and then column
// order.
template <typename scalar_t>
void write_pairs(
  const CandidateSearch<scalar_t> &search,
  const HitMasks &masks,
  int64_t n_candidates,
  int nthreads,
  const std::vector<std::vector<int64_t>> &offsets,
  std::vector<torch::Tensor> &idx_i,
  std::vector<torch::Tensor> &idx_j
) {
  const size_t n_thresholds = offsets.size();
  const int64_t n_words = masks.n_words;
  std::vector<int32_t *> out_i(n_thresholds);
  std::vector<int32_t *> out_j(n_thresholds);
  std::vector<int64_t> length(n_thresholds);
  for (size_t k = 0; k < n_thresholds; ++k) {
    out_i[k] = idx_i[k].data_ptr<int32_t>();
    out_j[k] = idx_j[k].data_ptr<int32_t>();
    length[k] = idx_i[k].size(0);
  }

  for_each_write_row(
    search,
    masks,
    n_candidates,
    nthreads,
    offsets,
    length,
    [&](
      size_t k,
      const int64_t *index_a,
      const int64_t *index_b,
      int64_t row,
      const MaskWord *row_mask,
      int64_t &slot,
      int64_t stop
    ) {
      // Cannot truncate: `atom_pairs_within_thresholds_cpu` checks that
      // every index, and the padding value, fits `int32_t`.
      const int32_t atom_a = static_cast<int32_t>(index_a[row]);
      int32_t *dst_i = out_i[k];
      int32_t *dst_j = out_j[k];
      for_each_row_hit(
        row_mask, n_words, slot, stop, [&](int64_t col, int64_t s) {
          dst_i[s] = atom_a;
          dst_j[s] = static_cast<int32_t>(index_b[col]);
        }
      );
    }
  );
}

// Writes remapped ghost pairs directly into `(idx_i, idx_j, pair_shift)`
// without intermediate ghost-pair buffers, assuming `tile_a` holds the primary
// side so relative shifts are `shift[b] - shift[a]`.
template <typename scalar_t, typename shift_t>
void write_remapped_pairs(
  const CandidateSearch<scalar_t> &search,
  const HitMasks &masks,
  int64_t n_candidates,
  int nthreads,
  const std::vector<std::vector<int64_t>> &offsets,
  const int32_t *owner_ptr,
  const shift_t *shift_ptr,
  std::vector<torch::Tensor> &idx_i,
  std::vector<torch::Tensor> &idx_j,
  std::vector<torch::Tensor> &pair_shift
) {
  const size_t n_thresholds = offsets.size();
  const int64_t n_words = masks.n_words;
  std::vector<int32_t *> out_i(n_thresholds);
  std::vector<int32_t *> out_j(n_thresholds);
  std::vector<shift_t *> out_shift(n_thresholds);
  std::vector<int64_t> length(n_thresholds);
  for (size_t k = 0; k < n_thresholds; ++k) {
    out_i[k] = idx_i[k].data_ptr<int32_t>();
    out_j[k] = idx_j[k].data_ptr<int32_t>();
    out_shift[k] = pair_shift[k].data_ptr<shift_t>();
    length[k] = idx_i[k].size(0);
  }

  for_each_write_row(
    search,
    masks,
    n_candidates,
    nthreads,
    offsets,
    length,
    [&](
      size_t k,
      const int64_t *index_a,
      const int64_t *index_b,
      int64_t row,
      const MaskWord *row_mask,
      int64_t &slot,
      int64_t stop
    ) {
      const int64_t a = index_a[row];
      const int32_t owner_a = owner_ptr[a];
      const shift_t *shift_a = shift_ptr + a * 3;
      int32_t *dst_i = out_i[k];
      int32_t *dst_j = out_j[k];
      shift_t *dst_shift = out_shift[k];
      for_each_row_hit(
        row_mask, n_words, slot, stop, [&](int64_t col, int64_t s) {
          const int64_t b = index_b[col];
          dst_i[s] = owner_a;
          dst_j[s] = owner_ptr[b];
          write_shift_diff(dst_shift + s * 3, shift_ptr + b * 3, shift_a);
        }
      );
    }
  );
}

// Intel's and LLVM's OpenMP runtimes, which `icpx` and `clang++` link,
// keep their threads spinning for a while after a parallel region (the
// "blocktime", 200 ms by default). Torch runs its own thread pool, usually
// GCC's, right after the search, and would share the cores with them. This
// turns the spinning off for the search and restores the setting after it.
// GCC's runtime has no blocktime, so nothing changes there.
class NoSpinningAfterRegions {
  public:
    NoSpinningAfterRegions() {
#ifdef KMP_VERSION_MAJOR
      previous_ = kmp_get_blocktime();
      kmp_set_blocktime(0);
#endif
    }

    ~NoSpinningAfterRegions() {
#ifdef KMP_VERSION_MAJOR
      kmp_set_blocktime(previous_);
#endif
    }

    NoSpinningAfterRegions(const NoSpinningAfterRegions &) = delete;
    NoSpinningAfterRegions &operator=(const NoSpinningAfterRegions &) = delete;

  private:
    [[maybe_unused]] int previous_ = 0;
};

// Number of slots of a padded output holding `n_found` pairs: `capacity`
// if fixed, otherwise `n_found` rounded up to a multiple of `bucket`, but
// at least `minimum`. The same rule as `_capacity_for` in `list.py`.
int64_t capacity_for(
  int64_t n_found,
  std::optional<int64_t> capacity,
  int64_t bucket,
  int64_t minimum
) {
  if (capacity.has_value()) { return *capacity; }
  return std::max((n_found + bucket - 1) / bucket * bucket, minimum);
}

// Both passes, templated on the positions' scalar type. A function of its
// own because the `#pragma omp` lines of the passes may not appear inside
// the macro call `AT_DISPATCH_FLOATING_TYPES(...)`.
using SearchResult = std::
  tuple<torch::Tensor, torch::Tensor, std::optional<torch::Tensor>, int64_t>;

template <typename scalar_t>
std::vector<SearchResult> search_pairs(
  const torch::Tensor &index,
  const torch::Tensor &valid,
  const torch::Tensor &tile_a,
  const torch::Tensor &tile_b,
  const torch::Tensor &positions,
  const std::vector<double> &thresholds_sq,
  const bool *anchor_ptr,
  const int32_t *owner_ptr,
  const torch::Tensor *shift_c,
  std::optional<int64_t> pad_value,
  std::optional<int64_t> capacity,
  int64_t capacity_bucket,
  const std::vector<int64_t> &min_capacity
) {
  const NoSpinningAfterRegions no_spinning;
  const int nthreads = std::max(at::get_num_threads(), 1);
  const int64_t n_candidates = tile_a.size(0);
  const int64_t tile_width = index.size(1);
  const int64_t *index_ptr = index.data_ptr<int64_t>();
  const bool *valid_ptr = valid.data_ptr<bool>();

  // Every comparison, the exact test and the box skips alike, is made in
  // `scalar_t` against the squared thresholds rounded once to it, like the
  // Python path's: in `double`, a pair right at a threshold that rounds up
  // in `float` would be dropped here and kept there.
  const std::vector<scalar_t> thresholds_sq_scalar(
    thresholds_sq.begin(), thresholds_sq.end()
  );

  const TileGeometry<scalar_t> geometry = pack_tiles<scalar_t>(
    index_ptr,
    valid_ptr,
    positions.data_ptr<scalar_t>(),
    index.size(0),
    tile_width,
    nthreads
  );
  const size_t n_thresholds = thresholds_sq.size();
  HitMasks masks(n_candidates, static_cast<int64_t>(n_thresholds), tile_width);
  const CandidateSearch<scalar_t> search{
    index_ptr,
    valid_ptr,
    tile_a.data_ptr<int64_t>(),
    tile_b.data_ptr<int64_t>(),
    geometry,
    anchor_ptr,
    tile_width,
    masks.n_words,
    thresholds_sq_scalar,
    *std::max_element(thresholds_sq_scalar.begin(), thresholds_sq_scalar.end()),
  };

  const auto offsets = record_hit_masks(search, n_candidates, nthreads, masks);

  const bool remap = shift_c != nullptr;
  std::vector<int64_t> n_found(n_thresholds);
  std::vector<torch::Tensor> idx_i(n_thresholds);
  std::vector<torch::Tensor> idx_j(n_thresholds);
  std::vector<torch::Tensor> pair_shift(remap ? n_thresholds : 0);
  for (size_t k = 0; k < n_thresholds; ++k) {
    n_found[k] = offsets[k].back();
    const int64_t length = pad_value.has_value()
                             ? capacity_for(
                                 n_found[k],
                                 capacity,
                                 capacity_bucket,
                                 min_capacity.empty() ? 0 : min_capacity[k]
                               )
                             : n_found[k];
    idx_i[k] = torch::empty({length}, torch::kInt);
    idx_j[k] = torch::empty({length}, torch::kInt);
    request_huge_pages(idx_i[k].data_ptr(), idx_i[k].nbytes());
    request_huge_pages(idx_j[k].data_ptr(), idx_j[k].nbytes());
    if (remap) {
      pair_shift[k] = torch::empty({length, 3}, shift_c->options());
      request_huge_pages(pair_shift[k].data_ptr(), pair_shift[k].nbytes());
    }
  }

  if (!remap) {
    write_pairs(search, masks, n_candidates, nthreads, offsets, idx_i, idx_j);
  } else if (shift_c->scalar_type() == torch::kShort) {
    write_remapped_pairs<scalar_t, int16_t>(
      search,
      masks,
      n_candidates,
      nthreads,
      offsets,
      owner_ptr,
      shift_c->data_ptr<int16_t>(),
      idx_i,
      idx_j,
      pair_shift
    );
  } else {
    write_remapped_pairs<scalar_t, int64_t>(
      search,
      masks,
      n_candidates,
      nthreads,
      offsets,
      owner_ptr,
      shift_c->data_ptr<int64_t>(),
      idx_i,
      idx_j,
      pair_shift
    );
  }

  std::vector<SearchResult> results;
  results.reserve(n_thresholds);
  for (size_t k = 0; k < n_thresholds; ++k) {
    const int64_t n_padding = idx_i[k].size(0) - n_found[k];
    if (n_padding > 0) {
      idx_i[k].narrow(0, n_found[k], n_padding).fill_(*pad_value);
      idx_j[k].narrow(0, n_found[k], n_padding).fill_(*pad_value);
      if (remap) { pair_shift[k].narrow(0, n_found[k], n_padding).zero_(); }
    }
    if (remap) {
      results.emplace_back(idx_i[k], idx_j[k], pair_shift[k], n_found[k]);
    } else {
      results.emplace_back(idx_i[k], idx_j[k], std::nullopt, n_found[k]);
    }
  }
  return results;
}

// The triangles among a range of candidates of a triangle index
// (`tad_mctc.neighbor.triangles.Triangles`): what `Triangles.chunk` returns
// with `compact=True` on the pure-Python path, its candidates cut to the
// valid ones, the same triangles in the same order. Index math only.
//
// The Python path finds the closing side of every candidate by a binary
// search over all keys. Here, the candidates of an entry `a`, from its
// centre to `j`, are walked in order: they pair `a` with the following
// entries `b` of the centre, sorted by their other point `k` and shift.
// The closing sides, from `j` to `k` with the shift `S_k - S_j` (the codes
// are linear), have increasing keys in the same order, so one binary
// search per entry and a walk along the keys after it find them all, as in
// a sorted-list intersection.

// Candidates a thread decodes at least: fewer are not worth a thread.
constexpr int64_t kCandidatesPerThread = 16384;

// Thread count scaled to the number of candidates to process.
int threads_for(int64_t n_candidate) {
  return static_cast<int>(std::clamp<int64_t>(
    n_candidate / kCandidatesPerThread, 1, std::max(at::get_num_threads(), 1)
  ));
}

// The arrays of a triangle index, see `Triangles` in `triangles.py`.
struct TriangleIndex {
    const int64_t *first;  // (n_entry + 1,)
    const int32_t *centre; // (n_entry,)
    const int32_t *other;  // (n_entry,)
    const int64_t *code;   // (n_entry,), `nullptr` for a molecule
    const int64_t *key;    // (n_entry,), increasing
    int64_t n_entry;
    int64_t n_point;
    int64_t n_code; // the base of the codes cubed, one for a molecule

    // The key of the closing side of the candidate of entries `a` and `b`,
    // as `_key` in `triangles.py` computes it.
    int64_t closing_key(int64_t a, int64_t b) const {
      const int64_t pair = int64_t{other[a]} * n_point + other[b];
      if (code == nullptr) { return pair; }
      return pair * n_code + (code[b] - code[a] + (n_code - 1) / 2);
    }
};

// Calls `on_triangle(b, s)` for every candidate pairing entry `a` with an
// entry `b` in `[b_begin, b_end)` whose closing side `s` exists in
// `[search_begin, search_end)` of `index.key`.
template <typename Callback>
inline void for_each_triangle(
  const TriangleIndex &index,
  int64_t a,
  int64_t b_begin,
  int64_t b_end,
  const int64_t *search_begin,
  const int64_t *search_end,
  Callback &&on_triangle
) {
  if (b_begin >= b_end || search_begin >= search_end) { return; }
  const int64_t *key_begin = index.key;
  const int64_t *side =
    std::lower_bound(search_begin, search_end, index.closing_key(a, b_begin));
  for (int64_t b = b_begin; b < b_end && side != search_end; ++b) {
    const int64_t wanted = index.closing_key(a, b);
    while (side != search_end && *side < wanted) {
      ++side;
    }
    if (side == search_end || *side != wanted) { continue; }
    on_triangle(b, side - key_begin);
  }
}

// Entry indices `(a, b, s)` of one decoded triangle, buffered sequentially
// before materialising the six output rows of `triangles_cpu`.
struct RawTriangle {
    int64_t a;
    int64_t b;
    int64_t s;
};

// Writes the triangles among the candidates `[lo, hi)` sequentially to `out`
// and returns their number, at most `hi - lo`.
int64_t decode_triangles(
  const TriangleIndex &index, int64_t lo, int64_t hi, RawTriangle *out
) {
  if (lo >= hi) { return 0; }
  const int64_t *first = index.first;
  const int64_t *key_begin = index.key;
  const int64_t *key_end = index.key + index.n_entry;

  // The entry whose candidates hold `lo`: the last one starting at or
  // before it.
  int64_t a =
    std::upper_bound(first, first + index.n_entry + 1, lo) - first - 1;
  int64_t n = 0;
  for (; a < index.n_entry && first[a] < hi; ++a) {
    const int64_t begin = std::max(lo, first[a]);
    const int64_t end = std::min(hi, first[a + 1]);
    if (begin >= end) { continue; }

    // Candidate `first[a] + m` pairs `a` with entry `a + 1 + m`.
    const int64_t b_begin = a + 1 + (begin - first[a]);
    const int64_t b_end = a + 1 + (end - first[a]);
    for_each_triangle(
      index, a, b_begin, b_end, key_begin, key_end, [&](int64_t b, int64_t s) {
        out[n++] = RawTriangle{a, b, s};
      }
    );
  }
  return n;
}

// The arrays of a triangle index, checked and made contiguous, and the
// `TriangleIndex` that points into them: kept together, so that the arrays
// live while it is read.
struct CheckedIndex {
    torch::Tensor first, centre, other, code, key;
    TriangleIndex index;
};

CheckedIndex check_index(
  const torch::Tensor &first,
  const torch::Tensor &centre,
  const torch::Tensor &other,
  const std::optional<torch::Tensor> &code,
  const torch::Tensor &key,
  int64_t n_point,
  int64_t n_code
) {
  const int64_t n_entry = key.size(0);
  for (const torch::Tensor *t : {&first, &centre, &other, &key}) {
    TORCH_CHECK(t->device().is_cpu(), "the index must be on the CPU");
    TORCH_CHECK(t->dim() == 1, "the index must be one-dimensional");
  }
  TORCH_CHECK(first.scalar_type() == torch::kLong, "first must be int64");
  TORCH_CHECK(key.scalar_type() == torch::kLong, "key must be int64");
  TORCH_CHECK(centre.scalar_type() == torch::kInt, "centre must be int32");
  TORCH_CHECK(other.scalar_type() == torch::kInt, "other must be int32");
  TORCH_CHECK(first.size(0) == n_entry + 1, "first must have n_entry + 1");
  TORCH_CHECK(
    centre.size(0) == n_entry && other.size(0) == n_entry,
    "centre and other must have one element per entry"
  );
  TORCH_CHECK(n_point >= 0, "n_point must be non-negative");
  TORCH_CHECK(n_code >= 1, "n_code must be positive");

  CheckedIndex checked{
    first.contiguous(),
    centre.contiguous(),
    other.contiguous(),
    torch::Tensor(),
    key.contiguous(),
    TriangleIndex{},
  };
  if (code.has_value()) {
    TORCH_CHECK(code->device().is_cpu(), "code must be on the CPU");
    TORCH_CHECK(code->scalar_type() == torch::kLong, "code must be int64");
    TORCH_CHECK(
      code->dim() == 1 && code->size(0) == n_entry,
      "code must have one element per entry"
    );
    checked.code = code->contiguous();
  }
  checked.index = TriangleIndex{
    checked.first.data_ptr<int64_t>(),
    checked.centre.data_ptr<int32_t>(),
    checked.other.data_ptr<int32_t>(),
    code.has_value() ? checked.code.data_ptr<int64_t>() : nullptr,
    checked.key.data_ptr<int64_t>(),
    n_entry,
    n_point,
    n_code,
  };
  return checked;
}

// Writes the candidates `[lo, hi)` to the six rows of `out` (`idx_c`,
// `idx_j`, `idx_k`, `side_cj`, `side_ck`, `side_jk`), each `stride` long,
// and their `valid`, from row `lo - start`: what `Triangles.chunk` computes
// without `compact`, value for value, also for the candidates that are none
// (their entries clamped to the last one, as there). The closing sides are
// found by the walk of `decode_triangles`.
void decode_candidates(
  const TriangleIndex &index,
  int64_t lo,
  int64_t hi,
  int64_t start,
  int64_t *out,
  bool *valid,
  int64_t stride
) {
  const int64_t n_entry = index.n_entry;
  const int64_t last = n_entry - 1;
  const int64_t *first = index.first;
  const int64_t total = first[n_entry];
  const int64_t *key_begin = index.key;
  const int64_t *key_end = index.key + n_entry;

  // The entry whose candidates hold `f`: the last one starting at or before
  // it, `n_entry` beyond the last candidate.
  int64_t a = std::upper_bound(first, first + n_entry + 1, lo) - first - 1;
  // The entry whose closing keys `side` walks along, `n_entry` for the
  // candidates beyond the last, which all have the same closing key.
  int64_t walked = -1;
  const int64_t *side = key_begin;
  for (int64_t f = lo; f < hi; ++f) {
    while (a < n_entry && first[a + 1] <= f) {
      ++a;
    }
    const int64_t side_cj = std::min(a, last);
    const int64_t side_ck =
      std::clamp(side_cj + 1 + f - first[side_cj], int64_t{0}, last);
    const int64_t wanted = index.closing_key(side_cj, side_ck);
    if (a != walked) {
      side = std::lower_bound(key_begin, key_end, wanted);
      walked = a;
    } else {
      while (side != key_end && *side < wanted) {
        ++side;
      }
    }
    const int64_t side_jk = std::min<int64_t>(side - key_begin, last);

    const int64_t row = f - start;
    out[row] = index.centre[side_cj];
    out[stride + row] = index.other[side_cj];
    out[2 * stride + row] = index.other[side_ck];
    out[3 * stride + row] = side_cj;
    out[4 * stride + row] = side_ck;
    out[5 * stride + row] = side_jk;
    valid[row] = f < total && key_begin[side_jk] == wanted;
  }
}

// The three-body (Axilrod-Teller-Muto) energy over the triangles of an
// index, from factors of its entries (pairs), as
// `tad_mctc.neighbor.atm.atm_energy` defines it: per triangle
//
//   e = G (U + 3/8 L) / (D U),   G = g g g,  U = u u u,  D = 1 + z z z,
//
// with `L` the angular polynomial of the three squared distances `u`, and
// the damping `1 / D`, whose coefficient the caller folds into `z` (zero
// for none). The
// triangles are walked as in `decode_triangles`, and each is evaluated where
// it is found, so nothing per triangle is stored, also not for the
// backward pass, which walks them again. The factors of an entry are one
// row of four, `u`, `g`, `z` and `1 / u`, so that a side is read from one
// place. A triangle with a side of `g = 0` (beyond the cutoff, or padding)
// is skipped: its energy is zero, and so is its derivative by every factor
// but that `g`, whose derivative the caller drops (it set `g` to zero
// where the pair is not live).
//
// The threads take whole centres (`centre_parts`): the sides `cj` and `ck`
// of a triangle are entries of its centre, so only the closing side `jk`
// can be another thread's.

// Factors per entry: `u`, `g`, `z` and `1 / u`.
constexpr int64_t kFactors = 4;

// Which quantities an ATM traversal computes.
enum class AtmMode { Forward, Backward, Fused };

// Real entries are sorted by ascending `centre` (the most significant field
// of `key`), followed by padded entries with `INT64_MAX`. Returns offsets so
// `[begin[p], begin[p + 1])` is the slice of `index.key` with `centre == p`,
// letting closing-side searches touch only atom `j`'s entries.
std::vector<int64_t> build_centre_begin(const TriangleIndex &index) {
  constexpr int64_t kPadKey = std::numeric_limits<int64_t>::max();
  std::vector<int64_t> begin(static_cast<size_t>(index.n_point + 1), 0);
  for (int64_t e = 0; e < index.n_entry && index.key[e] != kPadKey; ++e) {
    ++begin[static_cast<size_t>(index.centre[e]) + 1];
  }
  std::partial_sum(begin.begin(), begin.end(), begin.begin());
  return begin;
}

// The entries split among `nthreads` at the starts of centres, with about
// as many candidates each.
std::vector<int64_t> centre_parts(const TriangleIndex &index, int nthreads) {
  std::vector<int64_t> part(nthreads + 1, index.n_entry);
  part[0] = 0;
  const int64_t total = index.first[index.n_entry];
  for (int t = 1; t < nthreads; ++t) {
    int64_t a = std::lower_bound(
                  index.first, index.first + index.n_entry, total * t / nthreads
                ) -
                index.first;
    a = std::max(a, part[t - 1]);
    while (a > 0 && a < index.n_entry &&
           index.centre[a] == index.centre[a - 1]) {
      ++a;
    }
    part[t] = a;
  }
  return part;
}

// Unified ATM pass over entries `[begin, end)`. Energies are accumulated in
// one `double` array per thread (`energy`) so `Forward` and `Fused` share
// the exact same floating-point evaluation order and `float32` avoids
// catastrophic summation roundoff without multiple buffer copies.
// `Backward` and `Fused` accumulate per-entry `(du, we[, wx])` into `own`
// (for sides `cj` and `ck`) and `closing` (for closing side `jk`, with
// atomic adds when `kAtomic` is true). `Fused` uses compile-time unit
// weights (`ws = 3`) without reading `w`, and `!kDamped` omits the damping
// factor and third gradient column.
template <typename scalar_t, AtmMode kMode, bool kDamped, bool kAtomic>
void atm_pass_entries(
  const TriangleIndex &index,
  const std::vector<int64_t> &centre_begin,
  const scalar_t *factors,
  const scalar_t *w,
  int64_t begin,
  int64_t end,
  scalar_t *own,
  scalar_t *closing,
  double *energy
) {
  constexpr bool kEnergy = kMode != AtmMode::Backward;
  constexpr bool kBackward = kMode != AtmMode::Forward;
  constexpr int64_t kCols = kDamped ? 3 : 2;

  for (int64_t a = begin; a < end; ++a) {
    const scalar_t *fa = factors + kFactors * a;
    if (fa[1] == 0) { continue; }
    const int64_t n = index.first[a + 1] - index.first[a];
    if (n == 0) { continue; }

    const int64_t j = index.other[a];
    const int64_t *j_begin =
      index.key + centre_begin[static_cast<size_t>(j)];
    const int64_t *j_end =
      index.key + centre_begin[static_cast<size_t>(j + 1)];
    if (j_begin == j_end) { continue; }

    const scalar_t u1 = fa[0], g1 = fa[1];
    const scalar_t z1 = kDamped ? fa[2] : scalar_t(0);
    const scalar_t inv_u1 = kBackward ? fa[3] : scalar_t(0);
    const scalar_t w_a = kMode == AtmMode::Backward
                           ? w[index.centre[a]] + w[j]
                           : scalar_t(0);
    double e_a = 0.0;
    scalar_t du_a = 0, we_a = 0, wx_a = 0;

    for_each_triangle(
      index, a, a + 1, a + 1 + n, j_begin, j_end, [&](int64_t b, int64_t s) {
        const scalar_t *fb = factors + kFactors * b;
        const scalar_t *fs = factors + kFactors * s;
        if (fb[1] == 0 || fs[1] == 0) { return; }

        const scalar_t u2 = fb[0], u3 = fs[0];
        const scalar_t big_u = u1 * u2 * u3;
        const scalar_t zzz = kDamped ? z1 * fb[2] * fs[2] : scalar_t(0);
        const scalar_t inv_du =
          kDamped ? (scalar_t(1) / ((scalar_t(1) + zzz) * big_u))
                  : (scalar_t(1) / big_u);
        const scalar_t x = u1 + u2 - u3, y = u1 - u2 + u3, c = u2 + u3 - u1;
        const scalar_t l = x * y * c;
        const scalar_t g_du = g1 * fb[1] * fs[1] * inv_du;
        const scalar_t e = g_du * (big_u + scalar_t(0.375) * l);

        if constexpr (kEnergy) {
          const double e_d = static_cast<double>(e);
          e_a += e_d;
          energy[index.other[b]] += e_d;
        }

        if constexpr (kBackward) {
          const scalar_t ws =
            kMode == AtmMode::Fused ? scalar_t(3) : w_a + w[index.other[b]];
          const scalar_t we = ws * e;
          const scalar_t wx =
            kDamped ? we * zzz * (big_u * inv_du) : scalar_t(0);
          const scalar_t base = scalar_t(0.375) * ws * g_du;
          const scalar_t yc = y * c, xc = x * c, xy = x * y;

          du_a += base * (yc + xc - xy - l * inv_u1);
          we_a += we;
          if constexpr (kDamped) { wx_a += wx; }

          scalar_t *db = own + kCols * b;
          db[0] += base * (yc - xc + xy - l * fb[3]);
          db[1] += we;
          if constexpr (kDamped) { db[2] += wx; }

          const scalar_t du_s = base * (xc + xy - yc - l * fs[3]);
          scalar_t *ds = closing + kCols * s;
          if constexpr (kAtomic) {
#pragma omp atomic
            ds[0] += du_s;
#pragma omp atomic
            ds[1] += we;
            if constexpr (kDamped) {
#pragma omp atomic
              ds[2] += wx;
            }
          } else {
            ds[0] += du_s;
            ds[1] += we;
            if constexpr (kDamped) { ds[2] += wx; }
          }
        }
      }
    );

    if constexpr (kBackward) {
      scalar_t *da = own + kCols * a;
      da[0] += du_a;
      da[1] += we_a;
      if constexpr (kDamped) { da[2] += wx_a; }
    }
    if constexpr (kEnergy) {
      energy[index.centre[a]] += e_a;
      energy[j] += e_a;
    }
  }
}

template <typename scalar_t, AtmMode kMode, bool kDamped, bool kAtomic>
void atm_pass_parts(
  const TriangleIndex &index,
  const std::vector<int64_t> &centre_begin,
  const scalar_t *factors,
  const scalar_t *grad,
  const std::vector<int64_t> &part,
  scalar_t *own,
  scalar_t *closing,
  double *energies
) {
  const int nthreads = static_cast<int>(part.size()) - 1;
#pragma omp parallel for num_threads(nthreads) schedule(static, 1)
  for (int t = 0; t < nthreads; ++t) {
    atm_pass_entries<scalar_t, kMode, kDamped, kAtomic>(
      index,
      centre_begin,
      factors,
      grad,
      part[t],
      part[t + 1],
      own,
      closing,
      energies != nullptr ? energies + t * index.n_point : nullptr
    );
  }
}

template <typename scalar_t, AtmMode kMode>
void dispatch_atm_parts(
  const TriangleIndex &index,
  const std::vector<int64_t> &centre_begin,
  const scalar_t *factors,
  const scalar_t *grad,
  const std::vector<int64_t> &part,
  scalar_t *own,
  scalar_t *closing,
  double *energies,
  bool damped,
  bool atomic
) {
  if constexpr (kMode == AtmMode::Forward) {
    if (damped) {
      atm_pass_parts<scalar_t, kMode, true, false>(
        index, centre_begin, factors, grad, part, own, closing, energies
      );
    } else {
      atm_pass_parts<scalar_t, kMode, false, false>(
        index, centre_begin, factors, grad, part, own, closing, energies
      );
    }
  } else if (damped) {
    if (atomic) {
      atm_pass_parts<scalar_t, kMode, true, true>(
        index, centre_begin, factors, grad, part, own, closing, energies
      );
    } else {
      atm_pass_parts<scalar_t, kMode, true, false>(
        index, centre_begin, factors, grad, part, own, closing, energies
      );
    }
  } else {
    if (atomic) {
      atm_pass_parts<scalar_t, kMode, false, true>(
        index, centre_begin, factors, grad, part, own, closing, energies
      );
    } else {
      atm_pass_parts<scalar_t, kMode, false, false>(
        index, centre_begin, factors, grad, part, own, closing, energies
      );
    }
  }
}

// Checks the packed `factors` of a triangle index, `(n_entry, 4)`.
void check_factors(const torch::Tensor &factors, int64_t n_entry) {
  TORCH_CHECK(factors.device().is_cpu(), "factors must be on the CPU");
  TORCH_CHECK(
    factors.dim() == 2 && factors.size(0) == n_entry &&
      factors.size(1) == kFactors,
    "factors must have shape (n_entry, 4)"
  );
  TORCH_CHECK(
    factors.scalar_type() == torch::kDouble ||
      factors.scalar_type() == torch::kFloat,
    "factors must be float32 or float64"
  );
}

// Sums per-thread `double` energy buffers `(nthreads, n_point)` in thread
// order and casts to `out_dtype`.
torch::Tensor
  sum_energies(const torch::Tensor &energies, torch::ScalarType out_dtype) {
  torch::Tensor energy;
  if (energies.size(0) == 1) {
    energy = energies.squeeze(0);
  } else {
    energy = energies[0].clone();
    for (int64_t t = 1; t < energies.size(0); ++t) {
      energy.add_(energies[t]);
    }
  }
  return out_dtype == torch::kDouble ? energy : energy.to(out_dtype);
}

// Shared validation, setup, dispatch, and reduction for `atm_cpu`,
// `atm_backward_cpu`, and `atm_fused_cpu`.
template <AtmMode kMode>
std::pair<torch::Tensor, torch::Tensor> run_atm(
  const torch::Tensor &first,
  const torch::Tensor &centre,
  const torch::Tensor &other,
  const std::optional<torch::Tensor> &code,
  const torch::Tensor &key,
  int64_t n_point,
  int64_t n_code,
  const torch::Tensor &factors,
  const torch::Tensor *grad,
  bool damped,
  bool deterministic
) {
  constexpr bool kEnergy = kMode != AtmMode::Backward;
  constexpr bool kBackward = kMode != AtmMode::Forward;
  constexpr const char *kOpName = kMode == AtmMode::Forward
                                    ? "atm_cpu"
                                    : (kMode == AtmMode::Backward
                                         ? "atm_backward_cpu"
                                         : "atm_fused_cpu");

  const CheckedIndex checked =
    check_index(first, centre, other, code, key, n_point, n_code);
  const TriangleIndex &index = checked.index;
  check_factors(factors, index.n_entry);

  const int64_t kCols = damped ? 3 : 2;
  const int64_t total = index.first[index.n_entry];
  if (total == 0) {
    return {
      kEnergy ? torch::zeros({n_point}, factors.options()) : torch::Tensor(),
      kBackward ? torch::zeros({index.n_entry, kCols}, factors.options())
                : torch::Tensor(),
    };
  }

  const torch::Tensor factors_c = factors.contiguous();
  torch::Tensor grad_c;
  if constexpr (kMode == AtmMode::Backward) { grad_c = grad->contiguous(); }

  const NoSpinningAfterRegions no_spinning;
  const int nthreads = deterministic ? 1 : threads_for(total);
  const std::vector<int64_t> centre_begin = build_centre_begin(index);
  const std::vector<int64_t> part = centre_parts(index, nthreads);

  torch::Tensor energies;
  if constexpr (kEnergy) {
    energies = torch::zeros(
      {nthreads, n_point}, factors.options().dtype(torch::kDouble)
    );
  }
  torch::Tensor own, closing;
  if constexpr (kBackward) {
    own = torch::zeros({index.n_entry, kCols}, factors.options());
    closing = nthreads > 1 ? torch::zeros_like(own) : own;
  }

  AT_DISPATCH_FLOATING_TYPES(factors_c.scalar_type(), kOpName, [&] {
    dispatch_atm_parts<scalar_t, kMode>(
      index,
      centre_begin,
      factors_c.data_ptr<scalar_t>(),
      kMode == AtmMode::Backward ? grad_c.data_ptr<scalar_t>() : nullptr,
      part,
      kBackward ? own.data_ptr<scalar_t>() : nullptr,
      kBackward ? closing.data_ptr<scalar_t>() : nullptr,
      kEnergy ? energies.data_ptr<double>() : nullptr,
      damped,
      nthreads > 1
    );
  });

  if constexpr (kBackward) {
    if (nthreads > 1) { own.add_(closing); }
  }
  return {
    kEnergy ? sum_energies(energies, factors.scalar_type()) : torch::Tensor(),
    own,
  };
}

} // namespace

// Returns, per threshold, `(idx_i, idx_j, pair_shift, n_found)`. Without
// `owner`/`shift`, `pair_shift` is `None`. With `owner`/`shift` (without
// `anchor`), ghost pairs are remapped directly into atom indices and
// relative image shifts in the write pass. Without `pad_value`, outputs
// hold exactly `n_found` pairs; with it, they have `capacity_for` slots
// (with the `min_capacity` of each threshold, if given), with `pad_value`
// (and zero shifts) in the trailing padding slots.
std::vector<SearchResult> atom_pairs_within_thresholds_cpu(
  torch::Tensor index,
  torch::Tensor valid,
  torch::Tensor tile_a,
  torch::Tensor tile_b,
  torch::Tensor positions,
  std::vector<double> thresholds_sq,
  std::optional<torch::Tensor> anchor,
  std::optional<int64_t> pad_value,
  std::optional<int64_t> capacity,
  int64_t capacity_bucket,
  std::optional<torch::Tensor> owner,
  std::optional<torch::Tensor> shift,
  std::vector<int64_t> min_capacity
) {
  TORCH_CHECK(index.device().is_cpu(), "index must be a CPU tensor");
  TORCH_CHECK(valid.device().is_cpu(), "valid must be a CPU tensor");
  TORCH_CHECK(tile_a.device().is_cpu(), "tile_a must be a CPU tensor");
  TORCH_CHECK(tile_b.device().is_cpu(), "tile_b must be a CPU tensor");
  TORCH_CHECK(positions.device().is_cpu(), "positions must be a CPU tensor");
  TORCH_CHECK(index.scalar_type() == torch::kLong, "index must be int64");
  TORCH_CHECK(valid.scalar_type() == torch::kBool, "valid must be bool");
  TORCH_CHECK(tile_a.scalar_type() == torch::kLong, "tile_a must be int64");
  TORCH_CHECK(tile_b.scalar_type() == torch::kLong, "tile_b must be int64");
  TORCH_CHECK(
    positions.dim() == 2 && positions.size(1) == 3,
    "positions must have shape (nat, 3)"
  );
  TORCH_CHECK(index.dim() == 2, "index must have shape (ntile, tile_width)");
  TORCH_CHECK(
    index.sizes() == valid.sizes(), "index and valid must have the same shape"
  );
  TORCH_CHECK(capacity_bucket >= 1, "capacity_bucket must be positive");
  TORCH_CHECK(!thresholds_sq.empty(), "at least one threshold is required");
  TORCH_CHECK(
    owner.has_value() == shift.has_value(),
    "owner and shift must both be provided or both omitted"
  );
  TORCH_CHECK(
    min_capacity.empty() || min_capacity.size() == thresholds_sq.size(),
    "min_capacity must be empty or one per threshold"
  );

  // The pair indices are written as `int32_t`. Every real index is below
  // the number of positions, and the padding value is written as it is. The
  // pair counts, slots and offsets stay `int64_t`: a list can hold more
  // pairs than an `int32_t` counts, never more atoms.
  constexpr int64_t kMaxIndex = std::numeric_limits<int32_t>::max();
  TORCH_CHECK(
    positions.size(0) <= kMaxIndex,
    "positions has ",
    positions.size(0),
    " atoms, more than the int32 pair "
    "indices hold (",
    kMaxIndex,
    ")"
  );
  TORCH_CHECK(
    !pad_value.has_value() || (*pad_value >= 0 && *pad_value <= kMaxIndex),
    "pad_value ",
    pad_value.value_or(0),
    " does not fit the int32 pair "
    "indices (maximum ",
    kMaxIndex,
    ")"
  );

  // `anchor`, when given, is one boolean per atom: only pairs with at
  // least one anchor atom are returned (`nullptr` keeps every pair).
  torch::Tensor anchor_c;
  const bool *anchor_ptr = nullptr;
  if (anchor.has_value()) {
    TORCH_CHECK(anchor->device().is_cpu(), "anchor must be a CPU tensor");
    TORCH_CHECK(anchor->scalar_type() == torch::kBool, "anchor must be bool");
    TORCH_CHECK(
      anchor->dim() == 1 && anchor->size(0) == positions.size(0),
      "anchor must have shape (nat,)"
    );
    anchor_c = anchor->contiguous();
    anchor_ptr = anchor_c.data_ptr<bool>();
  }

  torch::Tensor owner_c;
  torch::Tensor shift_c;
  const int32_t *owner_ptr = nullptr;
  const torch::Tensor *shift_ptr = nullptr;
  if (owner.has_value()) {
    TORCH_CHECK(
      !anchor.has_value(),
      "owner and shift assume tile_a already holds the anchor side"
    );
    TORCH_CHECK(owner->device().is_cpu(), "owner must be a CPU tensor");
    TORCH_CHECK(shift->device().is_cpu(), "shift must be a CPU tensor");
    TORCH_CHECK(
      owner->dim() == 1 && owner->scalar_type() == torch::kInt &&
        owner->size(0) == positions.size(0),
      "owner must be a 1D int32 tensor matching positions"
    );
    TORCH_CHECK(
      shift->dim() == 2 && shift->size(0) == positions.size(0) &&
        shift->size(1) == 3,
      "shift must have shape (nat, 3) matching positions"
    );
    TORCH_CHECK(
      shift->scalar_type() == torch::kShort ||
        shift->scalar_type() == torch::kLong,
      "shift must be int16 or int64"
    );
    owner_c = owner->contiguous();
    shift_c = shift->contiguous();
    owner_ptr = owner_c.data_ptr<int32_t>();
    shift_ptr = &shift_c;
  }

  std::vector<SearchResult> results;
  AT_DISPATCH_FLOATING_TYPES(
    positions.scalar_type(), "atom_pairs_within_thresholds_cpu", [&] {
      results = search_pairs<scalar_t>(
        index.contiguous(),
        valid.contiguous(),
        tile_a.contiguous(),
        tile_b.contiguous(),
        positions.contiguous(),
        thresholds_sq,
        anchor_ptr,
        owner_ptr,
        shift_ptr,
        pad_value,
        capacity,
        capacity_bucket,
        min_capacity
      );
    }
  );
  return results;
}

// The triangles among the candidates `start` to `start + size` of a
// triangle index, as a `(6, n)` tensor of `int64_t`: the rows `idx_c`,
// `idx_j`, `idx_k`, `side_cj`, `side_ck` and `side_jk` of a
// `TriangleChunk`, in the order of the candidates (see `decode_triangles`).
//
// The candidates are split evenly among the threads. Each writes the
// triangles of its candidates into the part of a buffer they span, which
// holds them all, as there is at most one triangle per candidate; the
// parts are then copied together, in order, into the output.
torch::Tensor triangles_cpu(
  torch::Tensor first,
  torch::Tensor centre,
  torch::Tensor other,
  std::optional<torch::Tensor> code,
  torch::Tensor key,
  int64_t n_point,
  int64_t n_code,
  int64_t start,
  int64_t size
) {
  const CheckedIndex checked =
    check_index(first, centre, other, code, key, n_point, n_code);
  const TriangleIndex &index = checked.index;
  const int64_t n_entry = index.n_entry;
  TORCH_CHECK(start >= 0 && size >= 0, "start and size must be >= 0");

  // The candidates beyond the last are none.
  const int64_t total = index.first[n_entry];
  const int64_t lo = std::min(start, total);
  const int64_t hi = lo + std::min(size, total - lo);
  const int64_t n_candidate = hi - lo;
  if (n_candidate == 0) { return torch::empty({6, 0}, torch::kLong); }

  const NoSpinningAfterRegions no_spinning;
  const int nthreads = threads_for(n_candidate);
  const auto part = [&](int t) { return lo + n_candidate * t / nthreads; };
  std::vector<RawTriangle> buffer(static_cast<size_t>(n_candidate));
  std::vector<int64_t> offset(nthreads + 1, 0);

#pragma omp parallel for num_threads(nthreads) schedule(static, 1)
  for (int t = 0; t < nthreads; ++t) {
    offset[t + 1] = decode_triangles(
      index, part(t), part(t + 1), buffer.data() + (part(t) - lo)
    );
  }

  std::partial_sum(offset.begin(), offset.end(), offset.begin());
  const int64_t n_triangle = offset[nthreads];
  torch::Tensor triangles = torch::empty({6, n_triangle}, torch::kLong);
  int64_t *row0 = triangles.data_ptr<int64_t>();
  int64_t *row1 = row0 + n_triangle;
  int64_t *row2 = row1 + n_triangle;
  int64_t *row3 = row2 + n_triangle;
  int64_t *row4 = row3 + n_triangle;
  int64_t *row5 = row4 + n_triangle;

#pragma omp parallel for num_threads(nthreads) schedule(static, 1)
  for (int t = 0; t < nthreads; ++t) {
    const int64_t count = offset[t + 1] - offset[t];
    const RawTriangle *from = buffer.data() + (part(t) - lo);
    const int64_t dst = offset[t];
    for (int64_t k = 0; k < count; ++k) {
      const RawTriangle &tri = from[k];
      row0[dst + k] = index.centre[tri.a];
      row1[dst + k] = index.other[tri.a];
      row2[dst + k] = index.other[tri.b];
      row3[dst + k] = tri.a;
      row4[dst + k] = tri.b;
      row5[dst + k] = tri.s;
    }
  }
  return triangles;
}

// The candidates `start` to `start + size` of a triangle index, all of them,
// as `Triangles.chunk` returns them without `compact`: `(6, size)` int64
// rows (see `decode_candidates`) and `(size,)` `valid`. A fixed shape, for
// `torch.compile`, which calls this as a custom operator. The candidates are
// split evenly among the threads, each writing its own rows.
std::tuple<torch::Tensor, torch::Tensor> triangle_candidates_cpu(
  torch::Tensor first,
  torch::Tensor centre,
  torch::Tensor other,
  std::optional<torch::Tensor> code,
  torch::Tensor key,
  int64_t n_point,
  int64_t n_code,
  int64_t start,
  int64_t size
) {
  const CheckedIndex checked =
    check_index(first, centre, other, code, key, n_point, n_code);
  TORCH_CHECK(start >= 0 && size >= 0, "start and size must be >= 0");
  TORCH_CHECK(
    checked.index.n_entry > 0 || size == 0,
    "an index without entries has no candidates"
  );
  torch::Tensor rows = torch::empty({6, size}, torch::kLong);
  torch::Tensor valid = torch::empty({size}, torch::kBool);
  if (size == 0) { return {rows, valid}; }

  const NoSpinningAfterRegions no_spinning;
  const int nthreads = threads_for(size);
  const auto part = [&](int t) { return start + size * t / nthreads; };
  int64_t *rows_ptr = rows.data_ptr<int64_t>();
  bool *valid_ptr = valid.data_ptr<bool>();

#pragma omp parallel for num_threads(nthreads) schedule(static, 1)
  for (int t = 0; t < nthreads; ++t) {
    decode_candidates(
      checked.index, part(t), part(t + 1), start, rows_ptr, valid_ptr, size
    );
  }
  return {rows, valid};
}

// The energy of every point, `(n_point,)`, the sum of the energies `e` of
// its triangles (see `atm_pass_entries`), from the packed factors of the
// entries. Each thread adds into its own `double` array, summed in thread
// order.
torch::Tensor atm_cpu(
  torch::Tensor first,
  torch::Tensor centre,
  torch::Tensor other,
  std::optional<torch::Tensor> code,
  torch::Tensor key,
  int64_t n_point,
  int64_t n_code,
  torch::Tensor factors,
  bool damped
) {
  return run_atm<AtmMode::Forward>(
           first,
           centre,
           other,
           code,
           key,
           n_point,
           n_code,
           factors,
           nullptr,
           damped,
           false
  )
    .first;
}

// For the gradient `grad` of the energies of `atm_cpu`, per entry
// `(n_entry, 3)` when `damped` or `(n_entry, 2)` without damping: the
// derivative by `u`, and the sums of `w e` (and of `w e Z/D` when `damped`)
// over its triangles. The closing sides of several threads are added
// atomically; `deterministic` takes one thread for bit-identical runs.
torch::Tensor atm_backward_cpu(
  torch::Tensor first,
  torch::Tensor centre,
  torch::Tensor other,
  std::optional<torch::Tensor> code,
  torch::Tensor key,
  int64_t n_point,
  int64_t n_code,
  torch::Tensor factors,
  torch::Tensor grad,
  bool deterministic,
  bool damped
) {
  TORCH_CHECK(
    grad.device().is_cpu() && grad.dim() == 1 && grad.size(0) == n_point &&
      grad.scalar_type() == factors.scalar_type(),
    "grad must be a CPU tensor of shape (n_point,) and the dtype of factors"
  );
  return run_atm<AtmMode::Backward>(
           first,
           centre,
           other,
           code,
           key,
           n_point,
           n_code,
           factors,
           &grad,
           damped,
           deterministic
  )
    .second;
}

// The energies of `atm_cpu`, to the same bits, and the sums of
// `atm_backward_cpu` for a gradient of ones, in one pass over the
// triangles: the gradient of the sum of the energies, as forces take it,
// without a second pass.
std::tuple<torch::Tensor, torch::Tensor> atm_fused_cpu(
  torch::Tensor first,
  torch::Tensor centre,
  torch::Tensor other,
  std::optional<torch::Tensor> code,
  torch::Tensor key,
  int64_t n_point,
  int64_t n_code,
  torch::Tensor factors,
  bool damped
) {
  auto [energy, sums] = run_atm<AtmMode::Fused>(
    first,
    centre,
    other,
    code,
    key,
    n_point,
    n_code,
    factors,
    nullptr,
    damped,
    false
  );
  return {energy, sums};
}

// Digest of this file, set by the ahead-of-time build in `setup.py` (see
// `_native_flags.source_digest`), so that `_native.py` can tell whether the
// module was built from the installed source. Empty in a just-in-time
// build, which PyTorch recompiles whenever the source changes.
#ifndef TAD_MCTC_SOURCE_DIGEST
#define TAD_MCTC_SOURCE_DIGEST
#endif
#define TAD_MCTC_STRINGIFY(x) #x
#define TAD_MCTC_EXPAND_AND_STRINGIFY(x) TAD_MCTC_STRINGIFY(x)

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.attr("source_digest") =
    TAD_MCTC_EXPAND_AND_STRINGIFY(TAD_MCTC_SOURCE_DIGEST);
  m.def(
    "atom_pairs_within_thresholds_cpu",
    &atom_pairs_within_thresholds_cpu,
    "Exact atom pairs within thresholds (CPU, OpenMP)",
    py::arg("index"),
    py::arg("valid"),
    py::arg("tile_a"),
    py::arg("tile_b"),
    py::arg("positions"),
    py::arg("thresholds_sq"),
    py::arg("anchor") = py::none(),
    py::arg("pad_value") = py::none(),
    py::arg("capacity") = py::none(),
    py::arg("capacity_bucket") = 1,
    py::arg("owner") = py::none(),
    py::arg("shift") = py::none(),
    py::arg("min_capacity") = std::vector<int64_t>{}
  );
  m.def(
    "triangles_cpu",
    &triangles_cpu,
    "The triangles among candidates of a triangle index (CPU, OpenMP)",
    py::arg("first"),
    py::arg("centre"),
    py::arg("other"),
    py::arg("code"),
    py::arg("key"),
    py::arg("n_point"),
    py::arg("n_code"),
    py::arg("start"),
    py::arg("size")
  );
  m.def(
    "triangle_candidates_cpu",
    &triangle_candidates_cpu,
    "All candidates of a chunk of a triangle index (CPU, OpenMP)",
    py::arg("first"),
    py::arg("centre"),
    py::arg("other"),
    py::arg("code"),
    py::arg("key"),
    py::arg("n_point"),
    py::arg("n_code"),
    py::arg("start"),
    py::arg("size")
  );
  m.def(
    "atm_cpu",
    &atm_cpu,
    "ATM energies over the triangles of an index (CPU, OpenMP)",
    py::arg("first"),
    py::arg("centre"),
    py::arg("other"),
    py::arg("code"),
    py::arg("key"),
    py::arg("n_point"),
    py::arg("n_code"),
    py::arg("factors"),
    py::arg("damped") = true
  );
  m.def(
    "atm_backward_cpu",
    &atm_backward_cpu,
    "Backward pass of atm_cpu, per entry (CPU, OpenMP)",
    py::arg("first"),
    py::arg("centre"),
    py::arg("other"),
    py::arg("code"),
    py::arg("key"),
    py::arg("n_point"),
    py::arg("n_code"),
    py::arg("factors"),
    py::arg("grad"),
    py::arg("deterministic"),
    py::arg("damped") = true
  );
  m.def(
    "atm_fused_cpu",
    &atm_fused_cpu,
    "atm_cpu and atm_backward_cpu for a gradient of ones, in one "
    "pass (CPU, OpenMP)",
    py::arg("first"),
    py::arg("centre"),
    py::arg("other"),
    py::arg("code"),
    py::arg("key"),
    py::arg("n_point"),
    py::arg("n_code"),
    py::arg("factors"),
    py::arg("damped") = true
  );
}
