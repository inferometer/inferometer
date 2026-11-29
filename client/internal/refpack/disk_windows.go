//go:build windows

package refpack

// FreeDiskGB is unknown on Windows (-1: not checked).
func FreeDiskGB(string) float64 { return -1 }
