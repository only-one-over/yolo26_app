# Installation Optimization Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Make source and portable installation deterministic, safer, and easier for end users while preserving existing application features.

**Architecture:** Centralize environment setup in one Python bootstrap script used by Windows and POSIX wrappers. Pin the tested CPU/CUDA runtime, install the application as a normal package, validate the resulting environment, and create a desktop shortcut on Windows source installs.

**Tech Stack:** Python stdlib, venv, pip, PyTorch wheels, PowerShell shortcut creation.

---

### Scope

- Keep user feature implementations unchanged.
- Fix Python-version and CUDA profile inconsistencies.
- Avoid `pip install -e .` for end-user installs.
- Add a dry-run mode and post-install `pip check`.
- Create a Windows desktop shortcut for source installs.
- Update README and Windows distribution documentation.

### Verification

- Run bootstrap `--dry-run` for CPU and CUDA profiles.
- Compile the bootstrap script.
- Run existing focused tests without touching unrelated dirty changes.
- Check that wrappers call the shared bootstrap and documentation matches commands.
