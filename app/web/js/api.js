/* The API, in one place.
 *
 * Every call goes through `request`, so the API's one error shape
 * ({"error": {code, message, request_id}}) is unwrapped once rather than at
 * each call site. The request_id travels with the thrown error, because it is
 * the thing that finds the exact log lines for a failure - the whole reason
 * the API returns it.
 */

export class ApiError extends Error {
  constructor(message, code, requestId, status) {
    super(message);
    this.name = "ApiError";
    this.code = code;
    this.requestId = requestId;
    this.status = status;
  }
}

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(path, options);
  } catch (cause) {
    throw new ApiError("Could not reach the server. Is it still running?", "offline", null, 0);
  }

  let body = null;
  try {
    body = await response.json();
  } catch {
    // A non-JSON body on an error status is still an error worth reporting.
  }

  if (!response.ok) {
    const err = body && body.error ? body.error : {};
    throw new ApiError(
      err.message || `Request failed (${response.status})`,
      err.code || "unknown",
      err.request_id || null,
      response.status,
    );
  }
  return body;
}

/** Search the catalog. No model involved, so this costs nothing. */
export const searchDatasets = (q, { limit = 10, state = null } = {}) => {
  const params = new URLSearchParams({ q, limit: String(limit) });
  if (state) params.set("state", state);
  return request(`/v1/datasets?${params}`);
};

/** One dataset's real schema, read from the catalog. */
export const datasetDetail = (resourceId) =>
  request(`/v1/datasets/${encodeURIComponent(resourceId)}`);

/** Fetch rows and compute, through the same validators the chat path uses. */
export const aggregate = (resourceId, body) =>
  request(`/v1/datasets/${encodeURIComponent(resourceId)}/aggregate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
