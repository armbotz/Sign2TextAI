import React, { createContext, useContext, useState } from 'react';
import { Translation } from '../types/types';

interface TranslationContextType {
  savedTranslations: Translation[];
  addTranslation: (text: string) => void;
  deleteTranslation: (id: number) => void;
}

const TranslationContext = createContext<TranslationContextType | undefined>(undefined);

export function TranslationProvider({ children }: { children: React.ReactNode }) {
  const [savedTranslations, setSavedTranslations] = useState<Translation[]>([
    { id: 1, text: "Can you help me find the library?", date: "2 hrs ago" },
    { id: 2, text: "I would like a coffee please.", date: "Yesterday" }
  ]);

  const addTranslation = (text: string) => {
    if (!text.trim()) return;
    const newItem: Translation = {
      id: Date.now(),
      text,
      date: "Just now"
    };
    setSavedTranslations(prev => [newItem, ...prev]);
  };

  const deleteTranslation = (id: number) => {
    setSavedTranslations(prev => prev.filter(item => item.id !== id));
  };

  return (
    <TranslationContext.Provider value={{ savedTranslations, addTranslation, deleteTranslation }}>
      {children}
    </TranslationContext.Provider>
  );
}

export function useTranslations() {
  const context = useContext(TranslationContext);
  if (!context) throw new Error('useTranslations must be used within a TranslationProvider');
  return context;
}