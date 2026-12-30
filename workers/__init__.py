"""Worker process entrypoints. Each runs in its own process (never inside the API's event loop
or connection pools) and shuts down gracefully on SIGTERM."""
