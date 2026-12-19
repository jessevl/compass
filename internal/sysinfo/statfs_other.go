//go:build !linux

package sysinfo

// Volume is unknown outside Linux.
func Volume(string) (size, free int64, ok bool) { return 0, 0, false }
