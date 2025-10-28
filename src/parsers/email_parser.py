import os
import email
from email import policy
import extract_msg
from collections import defaultdict
import re
from typing import Dict, List, Union

class EmailParser:
    
    def parse(self, file_path, output_dir, return_bytes=False) -> Dict[str, Union[List[str], Dict[str, List[Dict[str, Union[str, bytes]]]]]]:
        """
        Parses an email file (.eml or .msg), saves the message body as .txt,
        and saves all attachments to the output directory.

        Args:
            file_path: Path to .eml or .msg file.
            output_dir: Directory to save body and attachments.
            return_bytes: If True, also return bytes for each attachment.

        Returns:
            dict with keys for each file type, each mapping to a list of file paths (or dicts with path/bytes for attachments).
        """
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        ext = os.path.splitext(file_path)[1].lower()
        if ext == '.eml':
            result = self._parse_eml(file_path, output_dir, return_bytes)
        elif ext == '.msg':
            result = self._parse_msg(file_path, output_dir, return_bytes)
        else:
            raise ValueError(f"Unsupported file extension: {ext}")

        # Flatten output to requested format
        output = {'body': [], 'attachments': {}}
        # Add all body.txt files
        for b in result.get('body', []):
            output['body'].append(b)
        # Group attachments by extension
        for ext, items in result.get('attachments', {}).items():
            output['attachments'][ext] = []
            for item in items:
                if ext == 'txt' and 'body.txt' in item['path']:
                    continue  # skip body.txt in txt list
                entry = {'path': item['path']}
                if return_bytes and 'bytes' in item:
                    entry['bytes'] = item['bytes']
                output['attachments'][ext].append(entry)
        return output

    def _clean_filenames(self, filename: str) -> str:
        filename = re.sub(r'[\\/:*?"<>|\s]+', '_', filename).strip('_')
        if len(filename) > 128:
            return filename[:128]
        return filename

    def _parse_eml(self, file_path, output_dir, return_bytes=False):
        with open(file_path, 'rb') as f:
            msg = email.message_from_binary_file(f, policy=policy.default)

        # Save body
        body = self._get_eml_body(msg)
        body_path = os.path.join(output_dir, 'body.txt')
        with open(body_path, 'w', encoding='utf-8') as f:
            f.write(body)

        bodies = [body_path]
        attachments = {}
        filename_counters = defaultdict(int)

        for part in msg.walk():
            filename = part.get_filename()
            content_disposition = part.get_content_disposition()
            content_id = part.get('Content-ID')
            content_type = part.get_content_type()

            if content_disposition == 'attachment' or (content_type.startswith('image/') and content_id):
                # Fallback to generated filename if none provided
                if not filename:
                    ext = content_type.split('/')[-1]
                    base_name = content_id.strip('<>') if content_id else 'inline_image'
                    filename_counters[base_name] += 1
                    filename = f"{base_name}_{filename_counters[base_name]}.{ext}"
                else:
                    # Ensure filename uniqueness
                    base, ext = os.path.splitext(filename)
                    filename_counters[filename] += 1
                    if filename_counters[filename] > 1:
                        filename = f"{base}_{filename_counters[filename]}{ext}"
                # Sanitize filename
                filename = self._clean_filenames(filename)

                ext = os.path.splitext(filename)[1].lower().lstrip('.') or 'bin'
                ext_folder = os.path.join(output_dir, ext)
                os.makedirs(ext_folder, exist_ok=True)
                att_path = os.path.join(ext_folder, filename)

                data = part.get_payload(decode=True)
                if data is None:
                    continue
                # Check for .msg or .eml attachment
                if ext == 'msg' or ext == 'eml' or filename.endswith((".eml", ".rfc822")):
                    # Save the attached file
                    with open(att_path, 'wb') as af:
                        af.write(data)
                    # Recursively parse the attached email file
                    embedded_output_dir = os.path.join(ext_folder, f"{os.path.splitext(filename)[0]}_embedded")
                    embedded_result = self.parse(att_path, embedded_output_dir, return_bytes)
                    # Aggregate body.txt files from embedded
                    bodies.extend(embedded_result.get('body', []))
                    # Aggregate attachments from embedded
                    for k, v in embedded_result.get('attachments', {}).items():
                        if k not in attachments:
                            attachments[k] = []
                        attachments[k].extend(v)
                    entry = {'path': att_path}
                    if return_bytes:
                        with open(att_path, 'rb') as ef:
                            entry['bytes'] = ef.read()
                    if ext not in attachments:
                        attachments[ext] = []
                    attachments[ext].append(entry)
                else:
                    # Save attachment as usual
                    with open(att_path, 'wb') as af:
                        af.write(data)
                    entry = {'path': att_path}
                    if return_bytes:
                        entry['bytes'] = data
                    if ext not in attachments:
                        attachments[ext] = []
                    attachments[ext].append(entry)

        return {'body': bodies, 'attachments': attachments}

    def _get_eml_body(self, msg):
        # Prefer plain text, fallback to html
        if msg.is_multipart():
            for part in msg.walk():
                ctype = part.get_content_type()
                if ctype == 'text/plain':
                    return part.get_payload(decode=True).decode(part.get_content_charset() or 'utf-8', errors='replace')
            for part in msg.walk():
                ctype = part.get_content_type()
                if ctype == 'text/html':
                    return part.get_payload(decode=True).decode(part.get_content_charset() or 'utf-8', errors='replace')
            return ""
        else:
            return msg.get_payload(decode=True).decode(msg.get_content_charset() or 'utf-8', errors='replace')
    
    def _is_msg_file(self, file_path):
        with open(file_path, "rb") as f:
            return f.read(8) == b'\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1'
    
    def _parse_msg(self, file_path, output_dir, return_bytes=False, depth=0):
        msg = extract_msg.Message(file_path)

        # Save body (plain or HTML fallback)
        body_text = msg.body or msg.htmlBody or ""
        body_path = os.path.join(output_dir, 'body.txt')
        os.makedirs(output_dir, exist_ok=True)
        with open(body_path, 'w', encoding='utf-8') as f:
            f.write(body_text)

        bodies = [body_path]
        attachments = {}
        filename_counters = defaultdict(int)

        for att in msg.attachments:
            filename = att.getFilename() or 'attachment'
            # Sanitize filename
            filename = self._clean_filenames(filename)
            ext = os.path.splitext(filename)[1].lower().lstrip('.') or 'bin'

            # Make filename unique
            filename_counters[filename] += 1
            if filename_counters[filename] > 1:
                base, ext_with_dot = os.path.splitext(filename)
                filename = f"{base}_{filename_counters[filename]}{ext_with_dot}"
                filename = self._clean_filenames(filename)

            ext_folder = os.path.join(output_dir, ext)
            os.makedirs(ext_folder, exist_ok=True)
            att_path = os.path.join(ext_folder, filename)

            data = att.data

            # Check for embedded .msg file
            if isinstance(data, extract_msg.Message):
                # Save embedded .msg to disk
                embedded_msg_path = att_path
                data.export(embedded_msg_path)
                # Recursively parse embedded .msg
                embedded_output_dir = os.path.join(ext_folder, f"{os.path.splitext(filename)[0]}_embedded")
                embedded_result = self._parse_msg(embedded_msg_path, embedded_output_dir, return_bytes, depth=depth+1)
                # Aggregate body.txt files from embedded
                bodies.extend(embedded_result.get('body', []))
                # Aggregate attachments from embedded
                for k, v in embedded_result.get('attachments', {}).items():
                    if k not in attachments:
                        attachments[k] = []
                    attachments[k].extend(v)
                entry = {'path': embedded_msg_path}
                if return_bytes:
                    with open(embedded_msg_path, 'rb') as ef:
                        entry['bytes'] = ef.read()
                # Optionally add embedded .msg file itself as attachment
                if ext not in attachments:
                    attachments[ext] = []
                attachments[ext].append(entry)
            elif ext == 'eml':
                # Save .eml attachment to disk
                with open(att_path, 'wb') as af:
                    af.write(data)
                # Recursively parse .eml file
                embedded_output_dir = os.path.join(ext_folder, f"{os.path.splitext(filename)[0]}_embedded")
                embedded_result = self.parse(att_path, embedded_output_dir, return_bytes)
                # Aggregate body.txt files from embedded
                bodies.extend(embedded_result.get('body', []))
                # Aggregate attachments from embedded
                for k, v in embedded_result.get('attachments', {}).items():
                    if k not in attachments:
                        attachments[k] = []
                    attachments[k].extend(v)
                entry = {'path': att_path}
                if return_bytes:
                    with open(att_path, 'rb') as ef:
                        entry['bytes'] = ef.read()
                if ext not in attachments:
                    attachments[ext] = []
                attachments[ext].append(entry)
            else:
                # Save attachment as usual
                with open(att_path, 'wb') as af:
                    af.write(data)
                entry = {'path': att_path}
                if return_bytes:
                    entry['bytes'] = data
                if ext not in attachments:
                    attachments[ext] = []
                attachments[ext].append(entry)

        return {'body': bodies, 'attachments': attachments}

# Example usage:
# parser = EmailParser()
# result = parser.parse('/path/to/email.eml', '/path/to/output_dir', return_bytes=True)
# print(result)
