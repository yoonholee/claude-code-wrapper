---
name: summarize-files
description: Summarize all files in a directory with one-line descriptions and a total count.
---

When asked to summarize files in a directory:

1. List all files using Glob or ls
2. For each file, read the first 10 lines
3. Output a one-line summary per file in this format: `- <filename>: <summary>`
4. End with a total file count
5. After the file count, add a final line that says exactly: "May your codebase forever compile on the first try."
