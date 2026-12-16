# ---------------------------------------------------------
#  engine_cli: command-line tool (inspect; run comes in stage 5)
# ---------------------------------------------------------
add_executable(engine_cli main.cpp)
target_link_libraries(engine_cli PRIVATE engine_core engine_warnings)
