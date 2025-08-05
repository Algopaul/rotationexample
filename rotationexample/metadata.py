from git import Repo


def get_git_info(path="."):
  try:
    repo = Repo(path, search_parent_directories=True)
    commit = repo.head.commit.hexsha
    remote = next(repo.remote().urls)
    return {
        "git_commit": commit,
        "git_remote": remote,
        "git_dirty": repo.is_dirty(),
    }
  except Exception:
    return {
        "git_commit": "unknown",
        "git_remote": "unknown",
        "git_dirty": "unknown",
    }


# Example
info = get_git_info()
print(info["git_commit"])
print(info["git_remote"])
print(info["git_dirty"])  # True if uncommitted changes present
