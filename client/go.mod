module github.com/inferometer/inferometer/client

go 1.26.0

toolchain go1.26.12

require (
	github.com/inferometer/inferometer/schema v0.0.0
	github.com/inferometer/inferometer/suite v0.0.0
)

require (
	github.com/ebitengine/purego v0.11.2 // indirect
	github.com/go-ole/go-ole v1.2.6 // indirect
	github.com/lufia/plan9stats v0.0.0-20211012122336-39d0f177ccd0 // indirect
	github.com/power-devops/perfstat v0.0.0-20260805114148-88456608a4f6 // indirect
	github.com/tklauser/go-sysconf v0.4.0 // indirect
	github.com/tklauser/numcpus v0.12.0 // indirect
	github.com/yusufpapurcu/wmi v1.2.4 // indirect
)

require (
	github.com/google/uuid v1.6.0
	github.com/inconshreveable/mousetrap v1.1.0 // indirect
	github.com/inferometer/inferometer/data v0.0.0
	github.com/klauspost/compress v1.20.5
	github.com/klauspost/cpuid/v2 v2.4.2
	github.com/shirou/gopsutil/v4 v4.26.10
	github.com/spf13/cobra v1.10.2
	github.com/spf13/pflag v1.0.9 // indirect
	golang.org/x/sys v0.48.0 // indirect
	gopkg.in/yaml.v3 v3.0.1 // indirect
)

replace github.com/inferometer/inferometer/schema => ../schema

replace github.com/inferometer/inferometer/suite => ../suite

replace github.com/inferometer/inferometer/data => ../data
