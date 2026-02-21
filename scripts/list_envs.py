#!/usr/bin/env python
"""List available Bullet environments and resolved default env."""

from __future__ import annotations

from rl_bullet.envs import PREFERRED_BULLET_ENVS, list_available_bullet_envs, resolve_env_id


def main() -> None:
    available = list_available_bullet_envs(verify_make=True)
    print("Preferred Bullet env priority:")
    for env_id in PREFERRED_BULLET_ENVS:
        print(f"- {env_id}")

    print("\nAvailable Bullet envs in current runtime:")
    if not available:
        print("- (none)")
    else:
        for env_id in available:
            print(f"- {env_id}")

    resolved = resolve_env_id("auto")
    print("\nResolved default env:")
    print(f"- requested: {resolved.requested_env_id}")
    print(f"- resolved: {resolved.resolved_env_id}")
    print(f"- fallback: {resolved.is_fallback_env}")
    print(f"- message: {resolved.message}")


if __name__ == "__main__":
    main()
