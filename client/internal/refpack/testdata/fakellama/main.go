// fakellama is a stand-in llama-server: GET /health, POST /completion (replies with the fixture file).
//
//	fakellama --port N --fixture FILE [ignored llama.cpp flags...]
package main

import (
	"fmt"
	"net/http"
	"os"
)

func arg(name string) string {
	for i, a := range os.Args {
		if a == name && i+1 < len(os.Args) {
			return os.Args[i+1]
		}
	}
	return ""
}

func main() {
	fix, _ := os.ReadFile(arg("--fixture"))
	if lg := arg("--argslog"); lg != "" {
		os.WriteFile(lg, []byte(fmt.Sprint(os.Args[1:])), 0o644)
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) { w.Write([]byte(`{"status":"ok"}`)) })
	mux.HandleFunc("/completion", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Write(fix)
	})
	http.ListenAndServe("127.0.0.1:"+arg("--port"), mux)
}
