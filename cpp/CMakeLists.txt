cmake_minimum_required(VERSION 3.16)
project(pricefeed CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra -Wpedantic)

find_package(CURL REQUIRED)
find_package(Threads REQUIRED)

add_library(feedcore src/engine.cpp src/sources.cpp src/parse.cpp src/http.cpp src/edgar.cpp src/reaction.cpp)
target_include_directories(feedcore PUBLIC include)
target_link_libraries(feedcore PUBLIC CURL::libcurl Threads::Threads)

add_executable(pricefeed src/main.cpp)
target_link_libraries(pricefeed PRIVATE feedcore)

add_executable(edgar_monitor src/monitor_main.cpp)
target_link_libraries(edgar_monitor PRIVATE feedcore)

enable_testing()
add_executable(feed_tests tests/test_main.cpp)
target_link_libraries(feed_tests PRIVATE feedcore)
add_test(NAME feed_tests COMMAND feed_tests)
