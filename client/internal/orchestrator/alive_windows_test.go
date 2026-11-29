//go:build windows

package orchestrator

func alive(pid int) bool { return false }
func killPID(pid int)    {}
