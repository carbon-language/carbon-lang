// Part of the Carbon Language project, under the Apache License v2.0 with LLVM
// Exceptions. See /LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef CARBON_COMMON_CHECKED_SAVE_AND_RESTORE_H_
#define CARBON_COMMON_CHECKED_SAVE_AND_RESTORE_H_

#include <functional>
#include <utility>

#include "common/check.h"

namespace Carbon {

// Sets a variable to a new value, and restores the original value when
// the CheckedSaveAndRestore is destroyed. CHECKs that the variable is still
// holding the new value when restoring the original value, to catch any data
// loss.
//
// The value must be copyable in order to compare with the new value at the time
// the CheckedSaveAndRestore is destroyed. If a Comparator is specified, it will
// be called with the (expected, actual) values when CheckedSaveAndRestore is
// destroyed. The default is to compare them with operator==.
template <typename T, typename Comparator = std::equal_to<>>
class [[nodiscard]] CheckedSaveAndRestore {
 public:
  CheckedSaveAndRestore(T& var, const T& new_value)
      : cmp_(Comparator{}),
        var_(&var),
        new_value_(new_value),
        orig_value_(std::exchange(var, new_value_)) {}

  CheckedSaveAndRestore(T& var, const T& new_value, Comparator cmp)
      : cmp_(std::move(cmp)),
        var_(&var),
        new_value_(new_value),
        orig_value_(std::exchange(var, new_value_)) {}

  ~CheckedSaveAndRestore() {
    CARBON_CHECK(cmp_(new_value_, *var_));
    *var_ = std::move(orig_value_);
  }

  CheckedSaveAndRestore(const CheckedSaveAndRestore&) = delete;
  auto operator=(const CheckedSaveAndRestore&)
      -> CheckedSaveAndRestore& = delete;

 private:
  Comparator cmp_;
  T* var_;
  T new_value_;
  T orig_value_;
};

template <typename T>
CheckedSaveAndRestore(T&, const T&) -> CheckedSaveAndRestore<T>;
template <typename T>
CheckedSaveAndRestore(T&, T&&) -> CheckedSaveAndRestore<T>;

template <typename T, typename Comparator>
CheckedSaveAndRestore(T&, const T&, Comparator cmp)
    -> CheckedSaveAndRestore<T, Comparator>;
template <typename T, typename Comparator>
CheckedSaveAndRestore(T&, T&&, Comparator cmp)
    -> CheckedSaveAndRestore<T, Comparator>;

}  // namespace Carbon

#endif  // CARBON_COMMON_CHECKED_SAVE_AND_RESTORE_H_
