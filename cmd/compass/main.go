// Command compass is the suite's local AI companion service.
//
//	compass serve                  run the API on :8040 (COMPASS_ADDR)
//	compass token add <app> [--admin]   create or replace an app's token and print it once
//	compass token list             list apps with a token
//	compass token revoke <app>     delete an app's token
//	compass health [--ready]       exit 0 when the local server answers /v1/health (the image's health check);
//	                               --ready: and every model is loaded
package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"

	"compass/internal/server"
	"compass/internal/store"
)

var version = "dev"

// shutdownWait bounds how long a stop waits for requests in flight. Docker's default stop timeout is 10 s; the
// children need about 2 s after it.
const shutdownWait = 7 * time.Second

func main() {
	slog.SetDefault(slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{Level: slog.LevelInfo})))
	args := os.Args[1:]
	if len(args) == 0 {
		args = []string{"serve"}
	}
	var err error
	switch args[0] {
	case "serve":
		err = serve()
	case "token":
		err = token(args[1:])
	case "health":
		err = health(len(args) > 1 && args[1] == "--ready")
	case "version":
		fmt.Println(version)
	default:
		err = errors.New("usage: compass serve | token add <app> [--admin] | token list | token revoke <app> | health [--ready] | version")
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "compass:", err)
		os.Exit(1)
	}
}

func serve() error {
	cfg := server.FromEnv()
	s, err := server.New(cfg, version)
	if err != nil {
		return err
	}
	sig, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	// The models keep running until the requests in flight are answered: they stop after the server has shut down.
	run, stopModels := context.WithCancel(context.Background())
	defer stopModels()
	s.Start(run)
	srv := &http.Server{Addr: cfg.Addr, Handler: s.Handler(), ReadHeaderTimeout: 10 * time.Second}
	closed := make(chan struct{})
	go func() {
		defer close(closed)
		<-sig.Done()
		slog.Info("stopping: waiting for requests in flight", "at_most", shutdownWait)
		sh, cancel := context.WithTimeout(context.Background(), shutdownWait)
		defer cancel()
		if err := srv.Shutdown(sh); err != nil {
			slog.Warn("requests still running; closing them", "err", err)
			_ = srv.Close()
		}
	}()
	slog.Info("compass listening", "addr", cfg.Addr, "version", version, "device", cfg.Device)
	if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	<-closed
	stopModels()
	time.Sleep(2 * time.Second) // let the children stop
	return nil
}

func token(args []string) error {
	cfg := server.FromEnv()
	ts, err := store.OpenTokens(cfg.TokensDB())
	if err != nil {
		return err
	}
	defer ts.Close()
	if len(args) == 0 {
		return errors.New("token add <app> [--admin] | token list | token revoke <app>")
	}
	switch args[0] {
	case "add":
		if len(args) < 2 {
			return errors.New("token add <app>")
		}
		admin := len(args) > 2 && args[2] == "--admin"
		tok, err := ts.Add(strings.ToLower(args[1]), admin)
		if err != nil {
			return err
		}
		fmt.Println(tok)
	case "list":
		l, err := ts.List()
		if err != nil {
			return err
		}
		for _, t := range l {
			role := "app"
			if t.Admin {
				role = "admin"
			}
			last := "never"
			if !t.LastUsed.IsZero() {
				last = t.LastUsed.Format(time.RFC3339)
			}
			fmt.Printf("%-12s %-5s created %s  last used %s\n", t.App, role, t.Created.Format(time.RFC3339), last)
		}
	case "revoke":
		if len(args) < 2 {
			return errors.New("token revoke <app>")
		}
		ok, err := ts.Revoke(strings.ToLower(args[1]))
		if err != nil {
			return err
		}
		if !ok {
			return fmt.Errorf("no token for %s", args[1])
		}
		fmt.Println("revoked", args[1])
	default:
		return fmt.Errorf("unknown token command %q", args[0])
	}
	return nil
}

// health checks that the server answers; with ready, also that every model is loaded.
func health(ready bool) error {
	addr := server.FromEnv().Addr
	if strings.HasPrefix(addr, ":") {
		addr = "127.0.0.1" + addr
	}
	c := &http.Client{Timeout: 4 * time.Second}
	resp, err := c.Get("http://" + addr + "/v1/health")
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	var h struct {
		Status string
		Ready  bool
	}
	_ = json.NewDecoder(resp.Body).Decode(&h)
	if resp.StatusCode != 200 {
		return fmt.Errorf("health %d", resp.StatusCode)
	}
	if ready && !h.Ready {
		return fmt.Errorf("models still loading")
	}
	return nil
}
