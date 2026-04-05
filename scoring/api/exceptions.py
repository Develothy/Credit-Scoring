"""
비즈니스 예외 체계

모든 비즈니스 예외는 BusinessError를 상속하며,
글로벌 예외 핸들러에서 일관된 에러 응답 형식으로 처리된다.
"""


class BusinessError(Exception):
    """비즈니스 예외 기반 클래스."""
    status_code: int = 500
    error_code: str = "internal_error"
    detail: str = "내부 오류가 발생했습니다"


class CustomerNotFoundError(BusinessError):
    """고객을 찾을 수 없음."""
    status_code = 404
    error_code = "customer_not_found"

    def __init__(self, customer_id: str):
        self.detail = f"고객 ID '{customer_id}'를 찾을 수 없습니다"
        super().__init__(self.detail)


class CustomerInactiveError(BusinessError):
    """비활성 고객."""
    status_code = 403
    error_code = "customer_inactive"

    def __init__(self, customer_id: str):
        self.detail = f"고객 ID '{customer_id}'는 비활성 상태입니다"
        super().__init__(self.detail)


class ConsentRequiredError(BusinessError):
    """동의 없음 또는 만료."""
    status_code = 403
    error_code = "consent_required"

    def __init__(self, customer_id: str, consent_type: str):
        self.detail = f"고객 '{customer_id}'의 {consent_type} 동의가 없거나 만료되었습니다"
        super().__init__(self.detail)


class ServiceUnavailableError(BusinessError):
    """서비스 사용 불가 (DB 미연결 등)."""
    status_code = 503
    error_code = "service_unavailable"

    def __init__(self, reason: str = "동의 검증 서비스를 사용할 수 없습니다"):
        self.detail = reason
        super().__init__(self.detail)


class StaleDataError(BusinessError):
    """고객 데이터가 오래됨."""
    status_code = 422
    error_code = "stale_data"

    def __init__(self, customer_id: str):
        self.detail = "고객 정보가 30일 이상 경과했습니다. PUT /customers/{customer_id}로 갱신 후 다시 요청해주세요."
        super().__init__(self.detail)


class IncompleteDataError(BusinessError):
    """고객 피처 데이터가 불완전함."""
    status_code = 422
    error_code = "incomplete_data"

    def __init__(self, missing_fields: list):
        self.detail = f"고객 정보가 불완전합니다. 누락 필드: {missing_fields}"
        super().__init__(self.detail)
