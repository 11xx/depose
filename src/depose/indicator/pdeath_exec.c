#define _GNU_SOURCE
#include <errno.h>
#include <limits.h>
#include <signal.h>
#include <stdlib.h>
#include <sys/prctl.h>
#include <unistd.h>

int main(int argc, char **argv) {
    if (argc < 3)
        return 127;
    char *end = NULL;
    errno = 0;
    long parent = strtol(argv[1], &end, 10);
    if (errno != 0 || end == argv[1] || *end != '\0' || parent <= 0 || parent > INT_MAX)
        return 127;
    if (prctl(PR_SET_PDEATHSIG, SIGKILL) != 0)
        return 127;
    if (getppid() != (pid_t)parent)
        return 127;
    execv(argv[2], &argv[2]);
    return 127;
}
