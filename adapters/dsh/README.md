## DeepSeek Harness adapter for naslens

Thin adapter that mounts the `naslens serve` routes onto the DSH web server, so the
generated gallery pages can open originals / download files without running a separate
process.

**naslens works fine without this.** Delete the adapter and the only thing you lose is
the in-browser "download original" button — `naslens serve` provides the same routes.

### Register

In your profile patch (`<DSH_HOME>/profiles/<profile>/cordis.patch.yml`):

```yaml
- insert:
    - id: naslens-dsh
      name: 'naslens-dsh'
      config:
        enabled: true
        indexPath: 'C:/naslens-index/photo.db'
        allowedRoots:
          - '\\nas\photos'
```

And add the dependency to the profile's `package.json`:

```json
"dependencies": { "naslens-dsh": "link:/path/to/naslens/adapters/dsh" }
```

Then `pnpm install` in the profile directory and restart DSH.

> DSH's loader resolves plugins **by package name**, not by path. Registering an
> absolute path silently no-ops — a mistake worth knowing about.

### Point galleries at DSH

```bash
export NASLENS_SERVER=http://127.0.0.1:3085
```

### Routes

| Route | Returns |
|---|---|
| `GET /pvs-file/orig/<id>` | Original file (HEIC auto-converted to JPEG for preview) |
| `GET /pvs-file/dl/<id>` | Original bytes, `attachment` |
| `GET /pvs-file/health` | Self-check JSON |

Only paths present in the naslens index **and** under `allowedRoots` are served.
