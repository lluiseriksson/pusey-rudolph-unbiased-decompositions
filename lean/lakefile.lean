import Lake
open Lake DSL

package «pusey_rudolph» where
  moreLeanArgs := #["-DwarningAsError=true"]

@[default_target]
lean_lib «PuseyRudolph» where