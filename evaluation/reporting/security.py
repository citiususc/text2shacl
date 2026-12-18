"""Public report projection: remove credentials, connection data, and raw model I/O."""
import re

_PRIVATE = re.compile(r'(?:token|secret|password|credential|authorization|cookie|api_key|base_url|endpoint|headers)',re.I)
_RAW = {'messages','response','raw_response','model_io','prompt','raw'}
_USAGE = {'input_tokens','output_tokens','total_tokens','reasoning_tokens','tokens_reported','total_tokens_reported',
          'input_tokens_reported','output_tokens_reported','max_tokens','max_new_tokens','max_output_tokens'}
_CONNECTION = re.compile(r'https?://[^\s<>"\']+',re.I)


def _safe_url(match):
    value = match.group(0)
    # Private connection credentials can also appear inside untrusted error text.
    authority = value.split('://',1)[1].split('/',1)[0]
    return '[redacted connection]' if '@' in authority or re.search(
        r'[?&](?:token|key|secret|password|signature|credential)=',value,re.I) else value


def public(value):
    if isinstance(value, dict):
        return {key:public(item) for key,item in value.items()
                if (key in _USAGE or not _PRIVATE.search(key)) and key not in _RAW}
    if isinstance(value, (tuple,list)):
        return [public(item) for item in value]
    if isinstance(value,str):
        return _CONNECTION.sub(_safe_url,value)
    return value
