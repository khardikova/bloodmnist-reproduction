# Release checks

Do not infer success from the existence of a command or checklist. Record actual
commands, exact commits/images and outputs. Preserve individual Git commits.

1. Review README scope, results, author name, citations and license exceptions.
2. Run check-project and relevant tests; ensure GitHub checks pass.
3. Run fresh-check on committed source. Record its exact tested commit and
   whether it reused checksummed raw inputs or downloaded new copies.
4. Rebuild and revalidate the Docker image after final source/lockfile changes.
   Old comparison records remain historical evidence for their original images.
5. Verify both workflow engines on the intended release software configuration.
   Documentation-only evidence updates should be identified separately from
   changes to scientific code, dependencies or workflow behavior.
6. Inspect the final report and its provenance. Verify optional demo absence is
   handled in a fresh checkout. Do not claim full training reproduction.
7. Choose the release version and date. Add only real values to CITATION.cff.
   Merge the reviewed branch, identify the final commit, and tag that commit.
8. Publish release notes and any selected report/provenance artifacts. Do not
   upload the large raw archives or trained weights by accident. A release DOI
   may be added only after an archive actually assigns it.

The current documentation step prepares these actions; it does not tag, publish
or certify a completed release. Keep the worktree and remote main synchronized.
