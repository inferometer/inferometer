package procinfo

import "testing"

func TestEngineSkipsWindowsHelpers(t *testing.T) {
	tr := Tree{Listener: Proc{PID: 1, Exe: `C:\llama\llama-server.exe`}, Children: []Proc{{PID: 2, Exe: `C:\Windows\System32\conhost.exe`}}}
	if got := tr.Engine().PID; got != 1 {
		t.Errorf("engine pid = %d, want the listener", got)
	}
}
