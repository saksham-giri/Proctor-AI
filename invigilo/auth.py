"""Password hashing and login sessions."""
import hashlib
import hmac
import secrets
import threading
import time

LOGIN_HOURS = 12
MAX_FAILURES = 5
LOCKOUT_SECONDS = 300
_SCRYPT = dict(n=2 ** 14, r=8, p=1)


def hash_password(password):
    salt = secrets.token_bytes(16)
    return salt.hex() + ':' + hashlib.scrypt(password.encode(), salt=salt, **_SCRYPT).hex()


def check_password(password, stored):
    salt, digest = stored.split(':')
    actual = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), **_SCRYPT)
    return hmac.compare_digest(actual.hex(), digest)


# checked when the email is unknown, so that takes as long as a wrong password
_DUMMY = hash_password(secrets.token_hex(8))


class Auth:
    def __init__(self, db):
        self.db = db
        self.failures = {}  # (email, ip) -> [times of recent failures]
        self.lock = threading.Lock()

    def login(self, email, password, ip):
        """Returns a session token, None if the details are wrong, or raises TimeoutError if locked out."""
        key, now = (email.lower(), ip), time.time()
        with self.lock:
            self.failures = {k: v for k, v in self.failures.items() if v[-1] > now - LOCKOUT_SECONDS}
            if len(self.failures.get(key, ())) >= MAX_FAILURES:
                raise TimeoutError
        user = self.db.one('SELECT id, password FROM users WHERE email = ?', email.lower())
        if not check_password(password, user['password'] if user else _DUMMY) or not user:
            with self.lock:
                self.failures.setdefault(key, []).append(now)
            return None
        with self.lock:
            self.failures.pop(key, None)
        token = secrets.token_urlsafe(32)
        self.db.run('DELETE FROM logins WHERE expires_at < ?', now)
        self.db.run('INSERT INTO logins VALUES (?, ?, ?)', self._hash(token), user['id'],
                    now + LOGIN_HOURS * 3600)
        return token

    def user(self, token):
        if not token:
            return None
        return self.db.one(
            'SELECT u.id, u.email, u.name, u.role FROM logins l JOIN users u ON u.id = l.user_id '
            'WHERE l.token_hash = ? AND l.expires_at > ?', self._hash(token), time.time())

    def logout(self, token):
        self.db.run('DELETE FROM logins WHERE token_hash = ?', self._hash(token))

    def set_password(self, user_id, password):
        """Change a password and sign the user out everywhere."""
        self.db.run('UPDATE users SET password = ? WHERE id = ?', hash_password(password), user_id)
        self.db.run('DELETE FROM logins WHERE user_id = ?', user_id)

    @staticmethod
    def _hash(token):
        return hashlib.sha256(token.encode()).hexdigest()
