# DermaDepth: Anatomical Dermal Depth-Axis Registration & Cross-Platform Spatial Niche Mapping Server

DermaDepth is a free, login-free, zero-cookie computational web server and OCI Docker suite for anatomical dermal-epidermal junction (DEJ) depth registration and cross-platform spatial niche mapping across human scarless oral mucosa, homeostatic skin, acute wound healing, pathological scarring (keloid, hypertrophic scar, scleroderma), and injectable biomaterial microsphere remodeling.

## Quick Local Docker Execution

```bash
docker build -t dermadepth .
docker run -p 8000:8000 dermadepth
```

Open `http://localhost:8000` (interactive workbench), `http://localhost:8000/help` (tutorial & REST API documentation), or `http://localhost:8000/api/v1/health`.

## License

MIT License (free and open access for all academic and non-commercial use).
