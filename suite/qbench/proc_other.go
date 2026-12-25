//go:build !unix && !windows

package qbench

import "os/exec"

func configureProcess(cmd *exec.Cmd) {}

func killProcessGroup(cmd *exec.Cmd) error {
	if cmd.Process == nil {
		return nil
	}
	return cmd.Process.Kill()
}

func limitProcess(*exec.Cmd) (release func()) { return func() {} }
