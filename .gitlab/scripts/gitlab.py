from os import environ, remove
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote
from uuid import uuid4
from zipfile import ZipFile

from requests import delete, get, post, put
from rest import RestError, RestWrapper

DATAEVAL_BUILD_PAT = "DATAEVAL_BUILD_PAT"

COMMITS = "repository/commits"
FILES = "repository/files"
MERGE_REQUESTS = "merge_requests"
TAGS = "repository/tags"
BRANCHES = "repository/branches"
PIPELINES = "pipelines"
JOBS = "jobs"
ARTIFACTS = "artifacts"
DOWNLOAD = "download"
PIPELINES = "pipelines"
NOTES = "notes"

LATEST_KNOWN_GOOD = "latest-known-good"


class Gitlab(RestWrapper):
    """Helper class wrapping Gitlab REST API calls."""

    def __init__(
        self,
        token: str | None = None,
        timeout: int = 10,
        verbose: bool = False,
    ) -> None:
        # Runs in GitLab CI, so the instance and project come from its predefined variables.
        project_url = f"{environ['CI_API_V4_URL']}/projects/{environ['CI_PROJECT_ID']}/"
        super().__init__(project_url, DATAEVAL_BUILD_PAT, token, timeout, verbose)
        self.headers = {"PRIVATE-TOKEN": self.token}

    def list_tags(self) -> list[dict[str, Any]]:
        """
        List project tags.

        Returns
        -------
        List[Dict[str, Any]]
            List of project tags

        Note
        ----
        https://docs.gitlab.com/ee/api/tags.html#list-project-repository-tags
        """
        return self._request(get, TAGS)

    def tag_exists(self, tag_name: str) -> bool:
        """
        Check whether a tag already exists in the project.

        Parameters
        ----------
        tag_name : str
            The name of the tag (e.g. "v0.1.0")

        Returns
        -------
        bool
            True if the tag exists, False otherwise

        Note
        ----
        https://docs.gitlab.com/ee/api/tags.html#get-a-single-repository-tag
        """
        try:
            self._request(get, f"{TAGS}/{quote(tag_name, safe='')}")
        except RestError as e:
            if e.status_code == 404:
                return False
            raise
        return True

    def add_tag(self, tag_name: str, ref: str = "main", message: str | None = None) -> dict[str, Any]:
        """
        Create a new tag.

        Parameters
        ----------
        tag_name : str
            The name of the tag (e.g. "v0.1.0")
        ref : str
            The tag, branch name or SHA to create the tag at
        message : str | None, default None
            Create an annotated tag with provided message

        Returns
        -------
        Dict[str, Any]:
            The response received after issuing the request

        Raises
        ------
        ValueError
            If the tag already exists (e.g. a concurrent pipeline created it first)

        Note
        ----
        https://docs.gitlab.com/ee/api/tags.html#create-a-new-tag
        """
        # Fail fast with a readable message rather than a bare 400 from the API
        if self.tag_exists(tag_name):
            raise ValueError(f"Tag {tag_name} already exists.")
        tag_content = {"tag_name": tag_name, "ref": ref}
        if message is not None:
            tag_content.update({"message": message})
        return self._request(post, TAGS, tag_content)

    def delete_tag(self, tag_name: str) -> None:
        """
        Delete a tag.

        Parameters
        ----------
        tag_name : str
            The name of the tag (e.g. "v0.1.0")

        Returns
        -------
        None

        Note
        ----
        https://docs.gitlab.com/ee/api/tags.html#delete-a-tag
        """
        try:
            self._request(delete, f"{TAGS}/{quote(tag_name, safe='')}")
        except RestError as e:
            # Don't fail if the tag doesn't exist (i.e. function is idempotent)
            if e.status_code != 404:
                raise

    def get_single_repository_branch(self, branch: str) -> dict[str, Any]:
        """
        Get a single repository branch.

        Parameters
        ----------
        branch_name : str
            The name of the branch (e.g. "releases/vX.Y")

        Returns
        -------
        Dict[str, Any]:
            The response received after issuing the request

        Note
        ----
        https://docs.gitlab.com/ee/api/branches.html#get-single-repository-branch
        """
        return self._request(get, f"{BRANCHES}/{branch}")

    def create_repository_branch(self, branch: str, ref: str) -> dict[str, Any]:
        """
        Create a repository branch.

        Parameters
        ----------
        branch_name : str
            The name of the branch (e.g. "releases/vX.Y")

        Returns
        -------
        Dict[str, Any]:
            The response received after issuing the request

        Note
        ----
        https://docs.gitlab.com/ee/api/branches.html#create-repository-branch
        """
        return self._request(post, BRANCHES, {"branch": branch, "ref": ref})

    def list_branches(self, search: str | None = None) -> list[dict[str, Any]]:
        """
        List project repository branches.

        Parameters
        ----------
        search : str | None, default None
            Filter branches by search string

        Returns
        -------
        List[Dict[str, Any]]
            List of repository branches

        Note
        ----
        https://docs.gitlab.com/ee/api/branches.html#list-repository-branches
        """
        params = {"per_page": "100"}
        if search is not None:
            params["search"] = search
        return self._request(get, BRANCHES, params)

    def delete_branch(self, branch: str) -> None:
        """
        Delete a repository branch.

        Parameters
        ----------
        branch : str
            The name of the branch to delete (will be URL-encoded)

        Note
        ----
        https://docs.gitlab.com/ee/api/branches.html#delete-repository-branch
        """
        try:
            self._request(delete, f"{BRANCHES}/{quote(branch, safe='')}")
        except RestError as e:
            if e.status_code != 404:
                raise

    def list_merge_requests(
        self,
        state: Literal["opened", "closed", "locked", "merged"] | None = None,
        target_branch: str | None = None,
        source_branch: str | None = None,
        search_title: str | None = None,
        order_by: Literal["created_at", "title", "merged_at", "updated_at"] | None = None,
    ) -> list[dict[str, Any]]:
        """
        List merge requests.

        Returns
        -------
        List[Dict[str, Any]]
            List of merge requests found using criteria

        Note
        ----
        https://docs.gitlab.com/ee/api/merge_requests.html#list-merge-requests
        """
        params = {"per_page": "100"}
        if state is not None:
            params.update({"state": state})
        if target_branch is not None:
            params.update({"target_branch": target_branch})
        if source_branch is not None:
            params.update({"source_branch": source_branch})
        if search_title is not None:
            params.update({"search": search_title, "in": "title"})
        if order_by is not None:
            params.update({"order_by": order_by})
        return self._request(get, MERGE_REQUESTS, params)

    def create_merge_request(
        self,
        title: str,
        description: str,
        source_branch: str = "develop",
        target_branch: str = "main",
    ) -> dict[str, Any]:
        """
        Create a merge request.

        Parameters
        ----------
        title : str
            The title text of the merge request
        description : str
            The description text for the body of the merge request
        source_branch : str, default "develop"
            The source branch that is being merged from
        target_branch : str, default "main"
            The target branch that is being merged into

        Returns
        -------
        Dict[str, Any]:
            The response received after issuing the request

        Note
        ----
        https://docs.gitlab.com/ee/api/merge_requests.html#create-mr
        """
        return self._request(
            post,
            MERGE_REQUESTS,
            None,
            {
                "title": title,
                "description": description,
                "source_branch": source_branch,
                "target_branch": target_branch,
            },
        )

    def update_merge_request(self, mr_iid: int, title: str, description: str) -> dict[str, Any]:
        """
        Updates a merge request.

        Parameters
        ----------
        mr_iid : int
            The id of the merge request to update
        title : str
            The title text of the merge request
        description : str
            The description text for the body of the merge request

        Returns
        -------
        Dict[str, Any]:
            The response received after issuing the request

        Note
        ----
        https://docs.gitlab.com/ee/api/merge_requests.html#update-mr
        """
        return self._request(
            put,
            [MERGE_REQUESTS, str(mr_iid)],
            None,
            {"title": title, "description": description},
        )

    def get_file(self, filepath: str, dest: str, ref: str = "main") -> None:
        """
        Gets the raw file content from the repository.

        Parameters
        ----------
        filepath : str
            The filepath for the repository file to download
        dest : str
            The local filepath to save the contents
        ref : str, default "main"
            The tag, branch name or SHA to retrieve the file from

        Note
        ----
        https://docs.gitlab.com/ee/api/repository_files.html#get-raw-file-from-repository
        """
        r = self._request(get, [FILES, filepath, "raw"], {"ref": ref})
        with open(dest, "wb") as f:
            f.write(r.content)

    def get_file_info(self, filepath: str, ref: str = "develop") -> dict[str, Any]:
        """
        Gets the file information from the repository.

        Parameters
        ----------
        filepath : str
            The filepath for the repository file info to retrieve
        ref : str, default "develop"
            The tag, branch name or SHA to retrieve the file info from

        Returns
        -------
        Dict[str, Any]
            The file information from the specified repository file

        Note
        ----
        https://docs.gitlab.com/ee/api/repository_files.html#get-file-from-repository
        """
        return self._request(get, [FILES, filepath], {"ref": ref})

    def push_file(self, filepath: str, branch: str, commit_message: str, content: str) -> dict[str, Any]:
        """
        Update a file in the repository.

        Parameters
        ----------
        filepath : str
            The filepath of the file to update
        branch : str
            The branch to update the file in
        commit_message : str
            The commit message when commiting the update
        content : str
            The contents of the file to update

        Returns
        -------
        Dict[str, Any]:
            The response received after issuing the request

        Note
        ----
        https://docs.gitlab.com/ee/api/repository_files.html#update-existing-file-in-repository
        """
        return self._request(
            put,
            [FILES, filepath],
            None,
            {
                "branch": branch,
                "commit_message": commit_message,
                "content": content,
            },
        )

    def list_commits(
        self,
        ref_name: str = "main",
        since: str | None = None,
        until: str | None = None,
        first_parent: bool = False,
    ) -> list[dict[str, Any]]:
        """
        List repository commits.

        Parameters
        ----------
        ref_name : str, default "main"
            The name of a repository branch, tag or revision range
        since : str | None, default None
            Only commits after or on this date (ISO 8601 format)
        until : str | None, default None
            Only commits before or on this date (ISO 8601 format)
        first_parent : bool, default False
            Follow only the first parent commit upon seeing a merge commit

        Returns
        -------
        List[Dict[str, Any]]
            List of commits found using criteria

        Note
        ----
        https://docs.gitlab.com/ee/api/commits.html#list-repository-commits
        """
        params: dict[str, str] = {"per_page": "100", "ref_name": ref_name}
        if since is not None:
            params["since"] = quote(since, safe="")
        if until is not None:
            params["until"] = quote(until, safe="")
        if first_parent:
            params["first_parent"] = "true"
        return self._request(get, COMMITS, params)

    def get_commit(self, sha: str) -> dict[str, Any]:
        """
        Get a single commit.

        Parameters
        ----------
        sha : str
            The commit hash or name of a repository branch or tag

        Returns
        -------
        Dict[str, Any]:
            The commit information for the specified sha

        Note
        ----
        https://docs.gitlab.com/ee/api/commits.html#get-a-single-commit
        """
        return self._request(get, [COMMITS, sha])

    def cherry_pick(self, sha: str, branch: str = "main") -> dict[str, Any]:
        """
        Cherry pick a commit.

        Parameters
        ----------
        sha : str
            The commit sha to cherry pick
        branch : str, default "main"
            The branch to apply the cherry pick to

        Returns
        -------
        Dict[str, Any]:
            The response received after issuing the request

        Note
        ----
        https://docs.gitlab.com/ee/api/commits.html#cherry-pick-a-commit
        """
        return self._request(post, [COMMITS, sha, "cherry_pick"], None, {"branch": branch})

    def get_artifacts(self, job: str, dest: str, ref: str = "main") -> None:
        """
        Gets the artifacts from the last successful pipeline run for the ref specified.

        Parameters
        ----------
        job : str
            The job from which to download artifacts
        dest : str
            The local filepath to save the extracted contents
        ref : str, default "main"
            The tag, branch name or SHA to retrieve the file from

        Note
        ----
        https://docs.gitlab.com/ee/api/job_artifacts.html#download-the-artifacts-archive
        """
        r = self._request(get, [JOBS, ARTIFACTS, ref, DOWNLOAD], {"job": job})
        temp_file = str(uuid4()) + ".zip"
        with open(temp_file, "wb") as f:
            f.write(r.content)
        Path(dest).mkdir(parents=True, exist_ok=True)
        with ZipFile(temp_file, "r") as z:
            z.extractall(dest)
        remove(temp_file)

    def commit(self, branch: str, commit_message: str, actions: list[dict[str, str]]):
        """
        Commits the specified actions to the repository at the branch specified.

        Parameters
        ----------
        branch : str
            The branch to make the commit at
        commit_message : str
            Commit message for the commit
        actions : List[Dict[str, str]]
            A list of actions to commit to the repository

        Note
        ----
        https://docs.gitlab.com/ee/api/commits.html#create-a-commit-with-multiple-files-and-actions
        """
        return self._request(
            post,
            [COMMITS],
            None,
            {
                "branch": branch,
                "commit_message": commit_message,
                "actions": actions,
            },
        )

    def get_pipeline_jobs(self, pipeline_iid: int):
        return self._request(get, [PIPELINES, str(pipeline_iid), JOBS])

    def create_merge_request_note(self, merge_request_iid: int, body: str):
        return self._request(post, [MERGE_REQUESTS, str(merge_request_iid), NOTES], {"body": body})

    def create_pipeline(self, ref: str) -> dict[str, Any]:
        """
        Create a new pipeline for the given branch or tag.

        Parameters
        ----------
        ref : str
            The branch or tag to run the pipeline for

        Returns
        -------
        Dict[str, Any]:
            The response received after issuing the request

        Note
        ----
        https://docs.gitlab.com/ee/api/pipelines.html#create-a-new-pipeline
        """
        return self._request(post, "pipeline", None, {"ref": ref})

    def run_pipeline(self, pipeline_id: int):
        return self._request(post, ["pipeline_schedules", str(pipeline_id), "play"])
