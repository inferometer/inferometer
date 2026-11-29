//go:build !windows

package refpack

import "syscall"

// FreeDiskGB returns the free space (GB) available to the user at path, or -1 if unknown.
func FreeDiskGB(path string) float64 {
	var s syscall.Statfs_t
	if err := syscall.Statfs(path, &s); err != nil {
		return -1
	}
	return float64(uint64(s.Bavail)*uint64(s.Bsize)) / (1 << 30)
}
