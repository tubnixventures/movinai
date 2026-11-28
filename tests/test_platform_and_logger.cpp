#include "core/logger.hpp"
#include "core/platform.hpp"
#include "tests/test_framework.hpp"

#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using namespace movin::core;

MOVIN_TEST(PlatformReportsValidSystemInfo) {
    const SystemInfo info = Platform::query_system_info();
    MOVIN_EXPECT_TRUE(info.logical_cores >= 1);
    MOVIN_EXPECT_TRUE(!info.os_name.empty());
    MOVIN_EXPECT_TRUE(!info.arch_name.empty());
    const std::string ts = Platform::utc_timestamp_iso8601();
    MOVIN_EXPECT_TRUE(ts.size() == 24 && ts.back() == 'Z');
    MOVIN_EXPECT_EQ(Platform::format_bytes(1024ULL * 1024ULL), std::string("1.00 MiB"));
}

MOVIN_TEST(LoggerFiltersAndWritesStructuredJsonFileThreadSafely) {
    const std::filesystem::path tmp_log =
        std::filesystem::temp_directory_path() / "movin_test_logger.jsonl";
    std::error_code ec;
    std::filesystem::remove(tmp_log, ec);

    LoggerConfig lcfg{};
    lcfg.min_level = LogLevel::Info;
    lcfg.file_path = tmp_log.string();
    lcfg.json_format = true;
    lcfg.console_enabled = false;
    Logger::instance().configure(lcfg);

    Logger::instance().debug("test", "should be filtered");

    std::vector<std::thread> workers;
    for (int t = 0; t < 4; ++t) {
        workers.emplace_back([t]() {
            for (int i = 0; i < 10; ++i) {
                Logger::instance().info("worker", "log event",
                                        {{"thread", std::to_string(t)}, {"iter", std::to_string(i)}});
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }
    Logger::instance().flush();

    std::ifstream ifs(tmp_log);
    MOVIN_EXPECT_TRUE(ifs.is_open());
    std::size_t line_count = 0;
    std::string line;
    while (std::getline(ifs, line)) {
        MOVIN_EXPECT_TRUE(line.find("should be filtered") == std::string::npos);
        MOVIN_EXPECT_TRUE(line.find("\"component\":\"worker\"") != std::string::npos);
        ++line_count;
    }
    MOVIN_EXPECT_EQ(line_count, 40ULL);

    Logger::instance().configure(LoggerConfig{});
    std::filesystem::remove(tmp_log, ec);
}

int main() {
    return movin::test::run_all_tests();
}
