//go:build windows

package qbench

import (
	"os/exec"
	"syscall"
	"unsafe"
)

func configureProcess(cmd *exec.Cmd) {}

func killProcessGroup(cmd *exec.Cmd) error {
	if cmd.Process == nil {
		return nil
	}
	return cmd.Process.Kill()
}

var (
	kernel32           = syscall.NewLazyDLL("kernel32.dll")
	createJobObject    = kernel32.NewProc("CreateJobObjectW")
	setInformationJob  = kernel32.NewProc("SetInformationJobObject")
	assignProcessToJob = kernel32.NewProc("AssignProcessToJobObject")
)

// jobLimits is JOBOBJECT_EXTENDED_LIMIT_INFORMATION.
type jobLimits struct {
	PerProcessUserTimeLimit, PerJobUserTimeLimit int64
	LimitFlags                                   uint32
	MinimumWorkingSetSize, MaximumWorkingSetSize uintptr
	ActiveProcessLimit                           uint32
	Affinity                                     uintptr
	PriorityClass, SchedulingClass               uint32
	IOCounters                                   [6]uint64
	ProcessMemoryLimit, JobMemoryLimit           uintptr
	PeakProcessMemoryUsed, PeakJobMemoryUsed     uintptr
}

const (
	jobExtendedLimitInformation = 9
	jobLimitJobMemory           = 0x200
	jobLimitKillOnClose         = 0x2000
	processSetQuotaTerminate    = 0x0100 | 0x0001
)

// limitProcess puts the program in a job with a memory limit; release ends the job and everything still in it. A system
// that refuses leaves the program with the time limit only.
func limitProcess(cmd *exec.Cmd) (release func()) {
	none := func() {}
	if createJobObject.Find() != nil || setInformationJob.Find() != nil || assignProcessToJob.Find() != nil {
		return none
	}
	h, _, _ := createJobObject.Call(0, 0)
	if h == 0 {
		return none
	}
	job := syscall.Handle(h)
	limits := jobLimits{LimitFlags: jobLimitJobMemory | jobLimitKillOnClose, JobMemoryLimit: pythonMemory - 1}
	if ok, _, _ := setInformationJob.Call(h, jobExtendedLimitInformation, uintptr(unsafe.Pointer(&limits)), unsafe.Sizeof(limits)); ok == 0 {
		_ = syscall.CloseHandle(job)
		return none
	}
	if p, err := syscall.OpenProcess(processSetQuotaTerminate, false, uint32(cmd.Process.Pid)); err == nil {
		_, _, _ = assignProcessToJob.Call(h, uintptr(p))
		_ = syscall.CloseHandle(p)
	}
	return func() { _ = syscall.CloseHandle(job) }
}
