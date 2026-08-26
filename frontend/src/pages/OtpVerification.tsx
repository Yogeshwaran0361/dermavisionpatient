import React, { useEffect } from 'react';
import { useNavigate } from 'react-router-dom';

export const OtpVerification: React.FC = () => {
  const navigate = useNavigate();

  useEffect(() => {
    navigate('/create-password', { replace: true });
  }, [navigate]);

  return null;
};
