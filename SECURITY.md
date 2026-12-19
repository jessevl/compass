# Security policy

## Supported versions

Only the latest release receives security fixes. Releases are listed on [GitHub Releases](https://github.com/jessevl/compass/releases); the image is `ghcr.io/jessevl/compass`.

## Reporting a vulnerability

Report it privately through GitHub: open the repository's **Security** tab and choose **Report a vulnerability**. Please do not open a public issue or pull request for a security problem.

Include the version, what you did, what happened and what you expected. A proof of concept helps.

## What to expect

You get an acknowledgement, then a fix in a new release, and a security advisory on GitHub that credits you if you wish. If a report turns out not to be a vulnerability, you get the reasoning.

## Security model

- **Compass is for a private network.** It speaks plain HTTP and is called by the servers of other apps, never by a browser. Do not publish its port to the internet.
- **Every call needs a token**, except `GET /v1/health`. There is one token per app. Only a SHA-256 hash is stored. Admin tokens can be made and revoked only on the command line.
- **Input is never logged**, unless a developer sets `COMPASS_DEBUG_RAW=1`. Results are cached under `/data/cache`, which can hold summaries of private text. Keep it as safe as the apps' own data, or delete it at any time.
- **Model output is untrusted.** Apps must treat it as text: never as HTML, a command or a decision.
- **Downloads are pinned** by URL and SHA-256. Base images and Python packages are pinned by digest or hash. Release images are signed with cosign.
- **The container runs as an unprivileged user** (uid 10001).
