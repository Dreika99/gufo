gufo_extension_target(
  NAME gufo_gigachat4
  SOURCES provider.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_core
)

gufo_extension_target(
  NAME gufo_gigachat4_hip
  SOURCES hip_runner.hpp
  LINK_LIBRARIES gufo_ext_runtime hip::host
)
if(TARGET gufo_gigachat4_hip)
  gufo_extension_hip_sources(gufo_gigachat4_hip SOURCES gigachat4.hip.cpp)
  target_compile_definitions(gufo_gigachat4 PRIVATE GIGACHAT4_HIP=1)
  target_link_libraries(gufo_gigachat4 PRIVATE gufo_gigachat4_hip)
endif()
