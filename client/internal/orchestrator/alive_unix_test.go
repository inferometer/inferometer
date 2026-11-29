//go:build !windows

package orchestrator

import "syscall"

func alive(pid int) bool { return syscall.Kill(pid, 0) == nil }
func killPID(pid int)    { _ = syscall.Kill(pid, syscall.SIGKILL) }
