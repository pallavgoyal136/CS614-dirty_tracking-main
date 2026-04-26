#ifndef CORRECTNESS_TESTING_SUITES_H
#define CORRECTNESS_TESTING_SUITES_H

#include "uvm_dt_test_common.h"

extern const TestCase kBasicTests[];
extern const size_t kBasicTestCount;

extern const TestCase kValidationTests[];
extern const size_t kValidationTestCount;

extern const TestCase kMigrationTests[];
extern const size_t kMigrationTestCount;

extern const TestCase kConcurrencyTests[];
extern const size_t kConcurrencyTestCount;

extern const TestCase kCoverageGapTests[];
extern const size_t kCoverageGapTestCount;

#endif
