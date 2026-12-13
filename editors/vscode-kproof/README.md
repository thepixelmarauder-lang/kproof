# kproof VS Code / Cursor Language Extension

Syntax highlighting, bracket matching, and kernel snippets for `.kp` (`kproof`) and `.kasm` (`kproof-asm`) files.

## Quick Local Install (No Build Required)

### Linux / macOS / WSL2

```bash
# VS Code
ln -s "$(pwd)/editors/vscode-kproof" ~/.vscode/extensions/kproof-lang

# Cursor
ln -s "$(pwd)/editors/vscode-kproof" ~/.cursor/extensions/kproof-lang
```

### Windows (PowerShell)

```powershell
# VS Code
Copy-Item -Recurse .\editors\vscode-kproof "$env:USERPROFILE\.vscode\extensions\kproof-lang"

# Cursor
Copy-Item -Recurse .\editors\vscode-kproof "$env:USERPROFILE\.cursor\extensions\kproof-lang"
```

Reload the editor window (`Ctrl+Shift+P` → `Developer: Reload Window`).

## Snippets Included (`.kp`)

- `kp-map` — verified elementwise `f32` SIMD kernel
- `kp-reduce` — verified multi-core `f64` guarded sum reduction
- `kp-compact` — verified branchless SIMD stream compaction (`emit`)
- `kp-helper-break` — pure scalar helper `fn` + bounded constant-loop `break`
