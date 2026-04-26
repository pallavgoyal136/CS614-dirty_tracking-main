#include "common/suites.h"

#include <cstring>
#include <string>
#include <vector>

int g_uvm_fd = -1;
int g_device = 0;
size_t g_page_size = 4096;
int g_assertions_total = 0;
int g_assertions_passed = 0;

static void append_tests(std::vector<const TestCase *> *out,
                         const TestCase *tests,
                         size_t count)
{
    for (size_t i = 0; i < count; ++i)
        out->push_back(&tests[i]);
}

static std::vector<const TestCase *> all_tests()
{
    std::vector<const TestCase *> tests;

    append_tests(&tests, kBasicTests, kBasicTestCount);
    append_tests(&tests, kValidationTests, kValidationTestCount);
    append_tests(&tests, kMigrationTests, kMigrationTestCount);
    append_tests(&tests, kConcurrencyTests, kConcurrencyTestCount);
    append_tests(&tests, kCoverageGapTests, kCoverageGapTestCount);

    return tests;
}

static void print_usage(const char *argv0)
{
    printf("Usage:\n");
    printf("  %s --list\n", argv0);
    printf("  %s [--suite NAME] [--test NAME] [--kind strict|probe|all]\n", argv0);
}

static bool matches_kind(const TestCase *test, const std::string &kind_filter)
{
    if (kind_filter == "all")
        return true;

    if (kind_filter == "strict")
        return test->kind == TestKind::Strict;

    if (kind_filter == "probe")
        return test->kind == TestKind::Probe;

    return false;
}

int main(int argc, char **argv)
{
    std::string suite_filter;
    std::string test_filter;
    std::string kind_filter = "all";
    bool list_only = false;
    bool has_filter = false;
    int tests_total = 0;
    int tests_passed = 0;
    std::vector<const TestCase *> selected;
    std::vector<const TestCase *> tests = all_tests();

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--list") == 0) {
            list_only = true;
        }
        else if (strcmp(argv[i], "--suite") == 0 && i + 1 < argc) {
            suite_filter = argv[++i];
            has_filter = true;
        }
        else if (strcmp(argv[i], "--test") == 0 && i + 1 < argc) {
            test_filter = argv[++i];
            has_filter = true;
        }
        else if (strcmp(argv[i], "--kind") == 0 && i + 1 < argc) {
            kind_filter = argv[++i];
            has_filter = true;
        }
        else {
            print_usage(argv[0]);
            return 1;
        }
    }

    for (const TestCase *test : tests) {
        if (!suite_filter.empty() && suite_filter != test->suite)
            continue;
        if (!test_filter.empty() && test_filter != test->name)
            continue;
        if (!matches_kind(test, kind_filter))
            continue;
        selected.push_back(test);
    }

    if (list_only) {
        for (const TestCase *test : (selected.empty() && !has_filter) ? tests : selected) {
            printf("%-14s %-28s %-6s %s\n",
                   test->suite,
                   test->name,
                   kind_string(test->kind),
                   test->summary);
        }
        return 0;
    }

    if (selected.empty()) {
        fprintf(stderr, "No tests matched the requested filters.\n");
        return 1;
    }

    if (!init_test_runtime())
        return 1;

    printf("Running %zu tests (kind=%s)\n", selected.size(), kind_filter.c_str());
    printf("UVM fd=%d page_size=%zu device=%d\n\n", g_uvm_fd, g_page_size, g_device);

    for (const TestCase *test : selected) {
        bool ok;

        ++tests_total;
        printf("[%s/%s] (%s) %s\n",
               test->suite,
               test->name,
               kind_string(test->kind),
               test->summary);

        ok = test->fn();
        if (ok)
            ++tests_passed;

        printf("  => %s\n\n", pass_fail(ok));
    }

    printf("Summary: tests %d/%d passed, assertions %d/%d passed\n",
           tests_passed,
           tests_total,
           g_assertions_passed,
           g_assertions_total);

    return tests_passed == tests_total ? 0 : 1;
}
