# Usage: cmake -DIN=x.spv -DOUT=x.h -DNAME=sym -P embed_spv.cmake
file(READ "${IN}" hex HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," body "${hex}")
file(WRITE "${OUT}" "// generated\n#include <cstddef>\nstatic const unsigned char ${NAME}[] = {${body}};\nstatic const size_t ${NAME}_size = sizeof(${NAME});\n")
